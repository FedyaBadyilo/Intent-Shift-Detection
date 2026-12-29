"""Fine-tune a single BERT classifier and choose checkpoints on validation."""

import argparse
import fcntl
import json
import math
import os
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from .experiment_log import RESULTS, atomic_json, log_result
from .metrics import SOURCES, at_best_threshold, describe, probabilities
from .token_cache import TokenData, build_cache

LABELS = {0: "NO_SHIFT", 1: "SHIFT"}


def load_configs(path):
    plan = json.loads(Path(path).read_text())
    return {name: plan["defaults"] | fields for name, fields in plan["runs"].items()}


def load_tokenizer(config):
    return AutoTokenizer.from_pretrained(
        config["model"], revision=config["revision"], local_files_only=True
    )


def length_batches(data, batch, seed, balance="natural"):
    """Build equally sized optimizer batches with local length sorting."""
    rng = np.random.default_rng(seed)
    n = len(data)
    if balance == "equal":
        if batch % 2:
            raise ValueError("Equal source sampling requires an even effective batch")
        n_batches = math.ceil(n / batch)
        sample_size = n_batches * (batch // 2)
        samples = []
        for source in SOURCES:
            population = np.flatnonzero(data.source == source)
            samples.append(
                np.concatenate(
                    [
                        rng.permutation(population)
                        for _ in range(math.ceil(sample_size / len(population)))
                    ]
                )[:sample_size]
            )
        # Each half-batch is sorted in pools. Batch order is then randomized.
        half_batch = batch // 2
        sorted_samples = [sort_pools(data, samples_s, half_batch) for samples_s in samples]
        batches = [np.concatenate(pair) for pair in zip(*sorted_samples, strict=True)]
    else:
        batches = sort_pools(data, rng.permutation(n), batch)
    rng.shuffle(batches)
    return batches


def sort_pools(data, order, batch):
    batches = []
    pool = batch * 32
    for start in range(0, len(order), pool):
        group = order[start : start + pool]
        group = group[np.argsort(data.length[group], kind="stable")]
        batches.extend(group[i : i + batch] for i in range(0, len(group), batch))
    return batches


def model_batch(data, indexes, pad_id, device):
    width = math.ceil(int(data.length[indexes].max()) / 8) * 8
    shape = (len(indexes), width)
    ids = np.full(shape, pad_id, dtype=np.int64)
    types = np.zeros(shape, dtype=np.int64)
    mask = np.zeros(shape, dtype=np.int64)
    for row, i in enumerate(indexes):
        n = data.length[i]
        ids[row, :n] = data.values[data.offset[i] : data.offset[i + 1]]
        types[row, data.boundary[i] : n] = 1
        mask[row, :n] = 1
    return {
        name: torch.from_numpy(value).to(device)
        for name, value in (("input_ids", ids), ("token_type_ids", types), ("attention_mask", mask))
    }


@torch.inference_mode()
def score(model, data, tokenizer, device, micro):
    model.eval()
    out = np.empty(len(data), dtype=np.float64)
    order = np.argsort(data.length, kind="stable")
    for start in range(0, len(data), micro):
        indexes = order[start : start + micro]
        batch = model_batch(data, indexes, tokenizer.pad_token_id, device)
        logits = model(**batch).logits.float()
        out[indexes] = (logits[:, 1] - logits[:, 0]).cpu().numpy()
    return out


def loss_weights(data, config):
    weights = np.ones(len(data), dtype=np.float32)
    if config["balance"] == "weighted":
        for source in SOURCES:
            mask = data.source == source
            weights[mask] *= len(data) / (len(SOURCES) * mask.sum())
    if config["class_weight"]:
        for target in LABELS:
            mask = data.target == target
            weights[mask] *= len(data) / (len(LABELS) * mask.sum())
    return weights


def train_epoch(
    model,
    auxiliary,
    optimizer,
    scheduler,
    train,
    tokenizer,
    device,
    config,
    epoch,
    micro,
):
    model.train()
    if auxiliary is not None:
        auxiliary.train()
    batches = length_batches(train, config["batch"], config["seed"] + epoch, config["balance"])
    weights = loss_weights(train, config)
    devices = [p for group in optimizer.param_groups for p in group["params"]]
    total_loss = torch.zeros((), device=device)
    aux_targets = None
    if auxiliary is not None:
        _, aux_targets = np.unique(train.transitions, return_inverse=True)
    started = perf_counter()
    for step, indexes in enumerate(batches, 1):
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, len(indexes), micro):
            part = indexes[start : start + micro]
            batch = model_batch(train, part, tokenizer.pad_token_id, device)
            y = torch.from_numpy(train.target[part]).to(device)
            w = torch.from_numpy(weights[part]).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                output = model(**batch, output_hidden_states=auxiliary is not None)
                ce = F.cross_entropy(output.logits.float(), y, reduction="none")
                q = config["gce"]
                if q:
                    ce = -torch.expm1(-q * ce) / q
                loss = (ce * w).sum()
                if auxiliary is not None:
                    aux_y = torch.from_numpy(aux_targets[part]).to(device)
                    aux_out = auxiliary(output.hidden_states[-1][:, 0])
                    aux_loss = F.cross_entropy(aux_out.float(), aux_y, reduction="none")
                    loss = loss + config["aux"] * (aux_loss * w).sum()
                loss = loss / len(indexes)
            loss.backward()
            total_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(devices, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step == 1 or step % 500 == 0:
            dt = perf_counter() - started
            print(
                f"epoch {epoch} step {step}/{len(batches)} avg_loss={total_loss.item() / step:.4f}"
                f" elapsed_s={dt:.1f}",
                flush=True,
            )
    sampling = {}
    seen = np.concatenate(batches)
    for source in SOURCES:
        selected = seen[train.source[seen] == source]
        sampling[source] = dict(exposures=len(selected), unique=len(np.unique(selected)))
    return total_loss.item() / len(batches), sampling


def save_best(model, tokenizer, directory, epoch):
    path = directory / f"epoch-{epoch}"
    partial = directory / f".epoch-{epoch}-partial"
    model.save_pretrained(partial)
    tokenizer.save_pretrained(partial)
    if path.exists():
        # A previous attempt saved this epoch before publishing its resume state.
        from shutil import rmtree

        rmtree(path)
    partial.rename(path)
    return path.name


def run_encoder(name, config, device, micro=None, trial=None):
    if not name or Path(name).name != name or name.startswith("."):
        raise ValueError("Invalid run name")
    directory = RESULTS / name
    directory.mkdir(parents=True, exist_ok=True)
    state_path = directory / "resume.pt"
    config_path = directory / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(f"{name}: stored configuration differs")
    atomic_json(config_path, config)
    if (directory / "metrics.json").exists():
        existing = json.loads((directory / "metrics.json").read_text())
        if existing["status"] == "complete":
            return existing["validation"]["s"]
        if existing["status"] == "pruned":
            import optuna

            raise optuna.TrialPruned(f"Pruned after epoch {existing['epoch']}")

    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    tokenizer = load_tokenizer(config)
    train_source = config.get("train_source")
    if train_source and (train_source not in SOURCES or config["balance"] != "natural"):
        raise ValueError("Single-source runs require one known source and natural sampling")
    selection_sources = (train_source,) if train_source else SOURCES
    train = TokenData(build_cache(tokenizer, "train", config), source=train_source)
    validation_path = build_cache(tokenizer, "validation", config)
    val = TokenData(validation_path, source=train_source)
    micro = config["micro"] if micro is None else micro
    if micro < 1 or config["batch"] % micro:
        raise ValueError("Microbatch must divide the effective batch size")
    model = AutoModelForSequenceClassification.from_pretrained(
        config["model"],
        revision=config["revision"],
        local_files_only=True,
        use_kernels=False,
        weights_only=True,
        num_labels=2,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
        classifier_dropout=config["dropout"],
    ).to(device)
    model.config.intent_shift_input = dict(mode=config["mode"], limit=config["limit"])
    auxiliary = None
    parameters = list(model.parameters())
    if config["aux"]:
        auxiliary = torch.nn.Linear(model.config.hidden_size, len(set(train.transitions))).to(
            device
        )
        parameters += list(auxiliary.parameters())
    optimizer = torch.optim.AdamW(
        parameters, lr=config["lr"], weight_decay=config["weight_decay"], fused=device == "cuda"
    )
    steps = math.ceil(len(train) / config["batch"]) * config["epochs"]
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config["warmup"]), steps)

    initial_epoch = 1
    history = []
    best = None
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        if auxiliary is not None:
            auxiliary.load_state_dict(state["auxiliary"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        initial_epoch = state["epoch"] + 1
        best, history = state["best"], state["history"]
        del state
        print(f"Resuming {name} at epoch {initial_epoch} with microbatch {micro}", flush=True)
        log_result(
            name,
            config,
            best | history[-1] | dict(history=history),
            final=initial_epoch > config["epochs"],
        )

    for epoch in range(initial_epoch, config["epochs"] + 1):
        started = perf_counter()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_loss, sampling = train_epoch(
            model,
            auxiliary,
            optimizer,
            scheduler,
            train,
            tokenizer,
            device,
            config,
            epoch,
            micro,
        )
        train_seconds = perf_counter() - started
        logits = score(model, val, tokenizer, device, micro)
        threshold, _ = at_best_threshold(
            val.target, logits, val.source, selection_sources=selection_sources
        )
        current = describe(val.target, logits, val.source, threshold, probabilities(logits))
        epoch_result = dict(
            epoch=epoch,
            train_seconds=train_seconds,
            peak_mib=(torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0),
            train_loss=train_loss,
            sampling=sampling,
            micro=micro,
            current=current,
            learning_rate=scheduler.get_last_lr()[0],
        )
        history.append(epoch_result)
        if best is None or current["s"] > best["validation"]["s"]:
            checkpoint = save_best(model, tokenizer, directory, epoch)
            truncation = json.loads(validation_path.with_suffix(".json").read_text())
            best = dict(
                best_epoch=epoch,
                checkpoint=checkpoint,
                threshold=threshold,
                validation=current,
                fixed_threshold=describe(val.target, logits, val.source, 0.0),
                truncation={source: truncation[source] for source in selection_sources},
            )
        state = dict(
            epoch=epoch,
            best=best,
            history=history,
            model=model.state_dict(),
            auxiliary=auxiliary.state_dict() if auxiliary is not None else None,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state() if device == "cuda" else None,
        )
        tmp = state_path.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, state_path)
        pruned = False
        if trial is not None:
            trial.report(current["s"], epoch)
            pruned = epoch < config["epochs"] and trial.should_prune()
        log_result(
            name,
            config,
            best | epoch_result | dict(history=history),
            final=epoch == config["epochs"],
            pruned=pruned,
        )
        print(f"{name} epoch {epoch} S={current['s']:.6f} seconds={train_seconds:.0f}", flush=True)
        if pruned:
            import optuna

            raise optuna.TrialPruned(f"Pruned after epoch {epoch}")
    return best["validation"]["s"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/binary_first.json")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--micro", type=int)
    parser.add_argument("runs", nargs="*")
    args = parser.parse_args()
    configs = load_configs(args.config)
    names = args.runs or list(configs)
    if any(name not in configs for name in names):
        parser.error("Unknown run in configuration")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".encoder.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in names:
            micro = args.micro or configs[name]["micro"]
            while True:
                try:
                    run_encoder(name, configs[name], args.device, micro=micro)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro == 1:
                        raise
                micro //= 2
                print(f"{name}: CUDA OOM; resuming with microbatch {micro}", flush=True)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
