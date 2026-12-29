"""Freeze validation decisions, then evaluate the frozen comparisons on the held-out test."""

import argparse
import fcntl
import hashlib
import json
import platform
from itertools import chain
from statistics import mean, stdev
from time import perf_counter_ns

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import baselines
from .encoder import load_configs, score
from .experiment_log import RESULTS, atomic_json, log_held_out
from .external_baselines import EXTERNAL, external_score, split_rows
from .metrics import SOURCES, describe, fit_temperature, probabilities
from .model_input import encode_messages
from .research_extensions import ABLATIONS, TRANSFER, extension_configs
from .search import record
from .selective import evaluate_selective, freeze_selective
from .token_cache import TokenData, build_cache
from .training_data import DATASET_REVISION, input_batches, prepare_inputs

FROZEN = RESULTS / "frozen.json"
TEST_RESULT = RESULTS / "test.json"
CONTROL_NAMES = ("majority", "always-shift", "random-prior")
SUPERVISED_BASELINES = ("tfidf-lr", "catboost")


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_file(name, entry):
    return RESULTS / name / entry["checkpoint"] / "model.safetensors"


def checkpoint_model(name, entry, device):
    path = checkpoint_file(name, entry).parent
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, use_kernels=False
        )
        .to(device)
        .eval()
    )
    return model, tokenizer


def encoder_scores(name, entry, split, device):
    model, tokenizer = checkpoint_model(name, entry, device)
    data = TokenData(build_cache(tokenizer, split, entry["config"]))
    values = score(model, data, tokenizer, device, entry["config"]["micro"])
    return values, data


def pick_by_validation(names):
    return max(names, key=lambda name: record(name)["validation"]["s"])


def sample_messages():
    rng = np.random.default_rng(42)
    rows = list(chain.from_iterable(input_batches("validation")))
    chosen = []
    for source in SOURCES:
        available = [i for i, row in enumerate(rows) if row["source"] == source]
        chosen.extend(rng.choice(available, 60, replace=False).tolist())
    rng.shuffle(chosen)
    return [rows[i]["messages"] for i in chosen]


@torch.inference_mode()
def measure_latency(name, entry, device, temperature, threshold):
    model, tokenizer = checkpoint_model(name, entry, device)
    config = entry["config"]
    torch.set_num_threads(4)
    examples = sample_messages()
    timings, lengths = [], []
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    prob_threshold = float(probabilities(threshold, temperature))
    for i, messages in enumerate(examples[:12] + examples):
        started = perf_counter_ns()
        encoded = encode_messages(tokenizer, messages, config["limit"], config["mode"])
        batch = {key: torch.tensor([value], device=device) for key, value in encoded.items()}
        logits = model(**batch).logits[0].double()
        prob = torch.sigmoid((logits[1] - logits[0]) / temperature).item()
        decision = prob >= prob_threshold
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= 12:
            timings.append((perf_counter_ns() - started) / 1e6)
            lengths.append(len(encoded["input_ids"]))
        assert isinstance(decision, bool)
    return dict(
        n=len(timings),
        batch=1,
        device=torch.cuda.get_device_name() if device == "cuda" else platform.machine(),
        cpu_threads=torch.get_num_threads(),
        p50=float(np.quantile(timings, 0.5)),
        p95=float(np.quantile(timings, 0.95)),
        tokens_p50=float(np.quantile(lengths, 0.5)),
        tokens_p95=float(np.quantile(lengths, 0.95)),
        peak_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
    )


def choose_checkpoint(names):
    score_top = max(record(name)["validation"]["s"] for name in names)
    top = [name for name in names if record(name)["validation"]["s"] == score_top]
    if len(top) == 1:
        return top[0]
    return min(
        top,
        key=lambda n: (
            measure_latency(n, record(n), "cpu", 1.0, record(n)["threshold"])["p95"],
            checkpoint_file(n, record(n)).stat().st_size,
        ),
    )


def pre_register(device):
    models = [*load_configs("configs/binary_first.json"), *extension_configs()]
    for path in sorted(RESULTS.glob("*/metrics.json")):
        name = path.parent.name
        if name.startswith("optuna-") or name.endswith(("-equal", "-weighted", "-class-weights")):
            if record(name)["status"] == "complete":
                models.append(name)
    candidates = [name for name in models if name not in TRANSFER.values()]
    winner = choose_checkpoint(candidates)
    repeated = {}
    for name in candidates:
        repeated.setdefault(name.split("-seed", 1)[0], []).append(name)
    finalists = []
    for config, runs in repeated.items():
        if len(runs) > 1:
            scores = [record(name)["validation"]["s"] for name in runs]
            finalists.append(dict(config=config, runs=runs, mean=mean(scores), sd=stdev(scores)))
    entries = {}
    for name in [*CONTROL_NAMES, *SUPERVISED_BASELINES, *EXTERNAL, *models]:
        entry = record(name)
        if entry["status"] != "complete":
            raise ValueError(f"{name}: experiment is incomplete")
        entries[name] = {key: entry[key] for key in ("config", "threshold", "validation")}
        if name in models:
            entries[name].update(
                checkpoint=entry["checkpoint"],
                sha256=checksum(checkpoint_file(name, entry)),
                best_epoch=entry["best_epoch"],
            )
        elif name in (*SUPERVISED_BASELINES, "e5-lr"):
            entries[name]["sha256"] = checksum(RESULTS / name / "baseline.joblib")
    # Persist the selected weights and thresholds before loading calibration data.
    selection_path = RESULTS / "selection.json"
    selection = dict(
        winner=winner,
        dataset_revision=DATASET_REVISION,
        models=models,
        entries=entries,
        external_reference=pick_by_validation(EXTERNAL),
        standard_reference=pick_by_validation(("tiny-standard", "base-standard")),
        classical_reference=pick_by_validation(SUPERVISED_BASELINES),
        finalists=finalists,
        config_comparison_seed=42,
        mixed_domain_reference="base-protected",
        ablations=list(ABLATIONS),
        transfer_runs=TRANSFER,
    )
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError("Validation selection has changed since this run was frozen")
    atomic_json(selection_path, selection)

    entry = entries[winner]
    logits, data = encoder_scores(winner, entry, "calibration", device)
    t = fit_temperature(data.target, logits)
    threshold = entry["threshold"]
    p_threshold = float(probabilities(threshold, t))
    selective = freeze_selective(probabilities(logits, t), p_threshold)
    val_z, val_data = encoder_scores(winner, entry, "validation", device)
    if not np.array_equal(val_z >= threshold, probabilities(val_z, t) >= p_threshold):
        raise RuntimeError("Calibrated probability threshold changed validation decisions")
    calibration = dict(
        temperature=t,
        logit_threshold=threshold,
        probability_threshold=p_threshold,
        before=describe(data.target, logits, data.source, threshold, probabilities(logits)),
        after=describe(data.target, logits, data.source, threshold, probabilities(logits, t)),
        n_validation=len(val_data),
    )
    frozen = selection | {"calibration": calibration, "selective": selective}
    atomic_json(FROZEN, frozen)
    return frozen


def paired_ci(y, sources, groups, a, b, draws=2000):
    """Stratified paired dialogue-group bootstrap of the difference in S."""
    rng = np.random.default_rng(42)
    differences = np.zeros(draws)
    for source in SOURCES:
        mask = sources == source
        _, inverse = np.unique(groups[mask], return_inverse=True)
        yy, aa, bb = y[mask], a[mask], b[mask]
        counts = np.stack(
            [np.bincount(inverse, weights=item) for item in (yy, yy * aa, aa, yy * bb, bb)],
            axis=-1,
        )
        for start in range(0, draws, 64):
            size = min(64, draws - start)
            sampled = rng.integers(0, len(counts), size=(size, len(counts)))
            positive, atp, apred, btp, bpred = counts[sampled].sum(axis=1).T
            af1 = np.divide(
                2 * atp, positive + apred, out=np.zeros(size), where=positive + apred > 0
            )
            bf1 = np.divide(
                2 * btp, positive + bpred, out=np.zeros(size), where=positive + bpred > 0
            )
            differences[start : start + size] += (af1 - bf1) / len(SOURCES)
    low, high = np.quantile(differences, [0.025, 0.975])
    return dict(draws=draws, low=float(low), high=float(high))


def subgroup_rates(target, prediction, sources, transitions, previous_dropped, dialogue, indexes):
    groups = {}
    ordered = {}
    repeated = np.zeros(len(target), dtype=bool)
    for i, (d, index) in enumerate(zip(dialogue, indexes, strict=True)):
        if target[i] == 1 and ordered.get(d) == index - 2:
            repeated[i] = True
        if target[i] == 1:
            ordered[d] = index
    for name in ("NEW_RELATED", "ADD_GOAL", "CLARIFY", "REFINE", "CORRECT", "CONTINUE"):
        groups[name] = transitions == name
    groups["consecutive_shift"] = repeated
    groups["previous_user_dropped"] = previous_dropped
    by_group = {}
    for name, mask in groups.items():
        by_group[name] = {
            source: dict(
                n=int(kept.sum()),
                true_shift=int(target[kept].sum()),
                predicted_shift=int(prediction[kept].sum()),
                errors=int((target[kept] != prediction[kept]).sum()),
            )
            for source in ("all", *SOURCES)
            for kept in [mask if source == "all" else mask & (sources == source)]
        }
    return by_group


def evaluate(device):
    if TEST_RESULT.exists():
        return json.loads(TEST_RESULT.read_text())
    frozen = json.loads(FROZEN.read_text()) if FROZEN.exists() else pre_register(device)
    winner = frozen["winner"]
    calib = frozen["calibration"]
    entries = frozen["entries"]
    for name, entry in entries.items():
        if "sha256" in entry:
            path = (
                checkpoint_file(name, entry)
                if name in frozen["models"]
                else (RESULTS / name / "baseline.joblib")
            )
            if checksum(path) != entry["sha256"]:
                raise RuntimeError(f"{name} weights differ from the frozen comparison")
    # No test predictions are generated before all the comparisons are locked.
    prepare_inputs("test")
    y, sources = split_rows("test")
    rows = list(chain.from_iterable(input_batches("test")))
    groups = np.asarray([row["dialogue_group"] for row in rows])
    eligible = y >= 0
    ambiguous = ~eligible
    if eligible.sum() != 18805 or ambiguous.sum() != 29:
        raise ValueError("Unexpected test eligibility or ambiguity counts")
    del rows

    results, predictions = {}, {}
    lexical_data = baselines.collect("test")
    for name, entry in entries.items():
        print(f"Frozen test: {name}", flush=True)
        threshold, p = entry["threshold"], None
        if name in frozen["models"]:
            z, tokens = encoder_scores(name, entry, "test", device)
            if not np.array_equal(tokens.target, y) or not np.array_equal(tokens.source, sources):
                raise ValueError(f"{name}: test ordering differs")
            p = probabilities(z, calib["temperature"] if name == winner else 1.0)
        elif name in EXTERNAL:
            z, p = external_score(name, "test", device)
        else:
            z, saved_threshold, p = baselines.score_saved(
                name, lexical_data, RESULTS / name / "metrics.json"
            )
            if saved_threshold != threshold:
                raise ValueError(f"{name}: stored threshold differs from the frozen threshold")
        predictions[name] = z[eligible] >= threshold
        val_p = p[eligible] if p is not None else None
        results[name] = describe(y[eligible], z[eligible], sources[eligible], threshold, val_p)
        if name == winner:
            if not np.array_equal(p >= calib["probability_threshold"], z >= threshold):
                raise ValueError("The calibrated threshold changed test decisions")
            uncalibrated = describe(
                y[eligible], z[eligible], sources[eligible], threshold, probabilities(z[eligible])
            )
            ambiguous_summary = dict(
                n=int(ambiguous.sum()),
                n_shift=int((z[ambiguous] >= threshold).sum()),
                median_probability=float(np.median(p[ambiguous])),
                p10=float(np.quantile(p[ambiguous], 0.1)),
                p90=float(np.quantile(p[ambiguous], 0.9)),
            )
            selective = evaluate_selective(
                y, z >= threshold, p, sources, calib["probability_threshold"], frozen["selective"]
            )
    del lexical_data

    refs = (
        frozen["standard_reference"],
        frozen["external_reference"],
        frozen["classical_reference"],
    )
    comparisons = {
        ref: dict(
            delta=results[winner]["s"] - results[ref]["s"],
            **paired_ci(
                y[eligible],
                sources[eligible],
                groups[eligible],
                predictions[winner],
                predictions[ref],
            ),
        )
        for ref in dict.fromkeys(refs)
    }
    latency = {
        dev: measure_latency(
            winner, entries[winner], dev, calib["temperature"], calib["logit_threshold"]
        )
        for dev in dict.fromkeys(("cpu", device))
    }
    standard = entries[frozen["standard_reference"]]
    # Define context-loss slices using the corresponding unprotected tokenizer/window.
    cfg = entries[winner]["config"].copy()
    cfg["mode"] = "standard"
    model, tokenizer = checkpoint_model(winner, entries[winner], "cpu")
    del model
    dropped = TokenData(build_cache(tokenizer, "validation", cfg)).previous_dropped
    val_z, tokens = encoder_scores(winner, entries[winner], "validation", device)
    val_rows = list(chain.from_iterable(input_batches("validation")))
    subgroups = subgroup_rates(
        tokens.target,
        val_z >= entries[winner]["threshold"],
        tokens.source,
        tokens.transitions,
        dropped,
        [r["dialogue_id"] for r in val_rows],
        [r["message_index"] for r in val_rows],
    )
    standard_z, _ = encoder_scores(frozen["standard_reference"], standard, "validation", device)
    control_groups = subgroup_rates(
        tokens.target,
        standard_z >= standard["threshold"],
        tokens.source,
        tokens.transitions,
        dropped,
        [r["dialogue_id"] for r in val_rows],
        [r["message_index"] for r in val_rows],
    )
    finalist_test = []
    for finalist in frozen["finalists"]:
        values = [results[name]["s"] for name in finalist["runs"]]
        finalist_test.append(finalist | {"test_mean": mean(values), "test_sd": stdev(values)})
    transfer = [
        dict(
            train_source=train_source,
            test_source=test_source,
            run=run,
            threshold=entries[run]["threshold"],
            **results[run][test_source],
        )
        for train_source, run in {
            **frozen["transfer_runs"],
            "joint": frozen["mixed_domain_reference"],
        }.items()
        for test_source in SOURCES
    ]
    test = dict(
        models=results,
        comparisons=comparisons,
        ambiguous=ambiguous_summary,
        subgroups=subgroups,
        standard_subgroups=control_groups,
        finalist_summary=finalist_test,
        uncalibrated=uncalibrated,
        latency=latency,
        weight_mib=checkpoint_file(winner, entries[winner]).stat().st_size / 2**20,
        transfer=transfer,
        ablations=list(frozen["ablations"]),
        selective=selective,
    )
    atomic_json(TEST_RESULT, test)
    return test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    with (RESULTS / ".encoder.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = (
            pre_register(args.device)
            if args.freeze_only and not FROZEN.exists()
            else (json.loads(FROZEN.read_text()) if args.freeze_only else evaluate(args.device))
        )
    print(f"Frozen release: {json.loads(FROZEN.read_text())['winner']}", flush=True)
    if not args.freeze_only:
        log_held_out(TEST_RESULT, result, json.loads(FROZEN.read_text())["winner"])
        print(f"Evaluated {len(result['models'])} frozen comparisons", flush=True)
