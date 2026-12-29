"""Frozen open models for semantic similarity, linear probing and zero-shot NLI."""

import argparse
import fcntl
import json
from itertools import chain
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from torch.nn import functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from .experiment_log import RESULTS, log_result
from .metrics import at_best_threshold, describe, probabilities
from .training_data import ARTIFACTS, input_batches, prepare_inputs

E5 = "intfloat/multilingual-e5-small"
E5_REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
NLI = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
NLI_REV = "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c"
EXTERNAL = (
    "cosine-current-previous",
    "cosine-current-history",
    "e5-lr",
    "nli-zero-shot",
    "nli-tuned",
)
HYPOTHESES = (
    "В последней реплике пользователь продолжает текущую задачу.",
    "В последней реплике пользователь ставит новую самостоятельную задачу.",
)
CACHE = ARTIFACTS / "external-baselines-v1"


def split_rows(split):
    prepare_inputs(split)
    y, sources = [], []
    for row in chain.from_iterable(input_batches(split)):
        y.append(-1 if row["target"] is None else row["target"])
        sources.append(row["source"])
    return np.asarray(y), np.asarray(sources)


def compact(text, max_chars):
    if len(text) > max_chars:
        return text[: max_chars // 2] + "\n" + text[-(max_chars - max_chars // 2) :]
    return text


def texts_for_embedding(row):
    messages = row["messages"]
    history = "\n".join(f"{m['role']}: {m['content']}" for m in messages[:-1])
    previous = next(m["content"] for m in reversed(messages[:-1]) if m["role"] == "user")
    return [
        f"query: {compact(text, 3072)}" for text in (history, messages[-1]["content"], previous)
    ]


def save_array(path: Path, values: np.ndarray) -> None:
    with path.with_suffix(".tmp").open("wb") as stream:
        np.save(stream, values, allow_pickle=False)
    path.with_suffix(".tmp").replace(path)


@torch.inference_mode()
def embedding_vectors(split, device):
    prepare_inputs(split)
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"e5-{split}.npy"
    if file.exists():
        return np.load(file, mmap_mode="r")
    tokenizer = AutoTokenizer.from_pretrained(E5, revision=E5_REV, local_files_only=True)
    model = (
        AutoModel.from_pretrained(E5, revision=E5_REV, local_files_only=True, use_kernels=False)
        .to(device)
        .eval()
    )
    n = len(split_rows(split)[0])
    shape = (n, 3, model.config.hidden_size)
    tmp = file.with_suffix(".tmp")
    embeddings = np.lib.format.open_memmap(tmp, mode="w+", dtype="float32", shape=shape)
    offset = 0
    started = perf_counter()
    for rows in input_batches(split, batch_size=256):
        texts = [text for row in rows for text in texts_for_embedding(row)]
        unique, inverse = np.unique(texts, return_inverse=True)
        encoded = np.empty((len(unique), shape[-1]), dtype=np.float32)
        order = sorted(range(len(unique)), key=lambda i: len(unique[i]))
        batch_size = 24 if device == "cuda" else 8
        for start in range(0, len(order), batch_size):
            indexes = order[start : start + batch_size]
            batch = tokenizer(
                unique[indexes].tolist(),
                max_length=384,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                hidden = model(**batch).last_hidden_state.float()
            mask = batch.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            encoded[indexes] = F.normalize(pooled, p=2, dim=1).cpu().numpy()
        embeddings[offset : offset + len(rows)] = encoded[inverse].reshape(-1, 3, shape[-1])
        offset += len(rows)
        if offset % 8192 == 0:
            print(f"E5 {split}: {offset}/{n}, {perf_counter() - started:.0f}s", flush=True)
    if offset != n:
        raise RuntimeError(f"E5 {split}: expected {n}, embedded {offset}")
    embeddings.flush()
    del embeddings
    tmp.replace(file)
    return np.load(file, mmap_mode="r")


def e5_features(embeddings):
    history, current = embeddings[:, 0], embeddings[:, 1]
    result = np.empty((len(current), 4 * current.shape[1] + 1), dtype=np.float32)
    width = current.shape[1]
    result[:, :width] = history
    result[:, width : 2 * width] = current
    np.subtract(history, current, out=result[:, 2 * width : 3 * width])
    np.abs(result[:, 2 * width : 3 * width], out=result[:, 2 * width : 3 * width])
    np.multiply(history, current, out=result[:, 3 * width : 4 * width])
    result[:, -1] = result[:, 3 * width : 4 * width].sum(axis=1)
    return result


@torch.inference_mode()
def nli_scores(split, device):
    prepare_inputs(split)
    CACHE.mkdir(parents=True, exist_ok=True)
    file = CACHE / f"nli-{split}.npy"
    if file.exists():
        return np.load(file)
    tokenizer = AutoTokenizer.from_pretrained(NLI, revision=NLI_REV, local_files_only=True)
    tokenizer.truncation_side = "left"
    model = (
        AutoModelForSequenceClassification.from_pretrained(
            NLI, revision=NLI_REV, local_files_only=True, use_kernels=False
        )
        .to(device)
        .eval()
    )
    entailment = next(
        int(i) for label, i in model.config.label2id.items() if label.lower() == "entailment"
    )
    chunks = []
    for batch in input_batches(split, batch_size=8):
        premise = []
        for row in batch:
            conversation = "\n".join(
                f"{'Последняя реплика пользователя' if i == len(row['messages']) - 1 else m['role']}: "
                f"{compact(m['content'], 1200)}"
                for i, m in enumerate(row["messages"][-7:], start=max(0, len(row["messages"]) - 7))
            )
            premise.extend([conversation, conversation])
        inputs = tokenizer(
            premise,
            list(HYPOTHESES) * len(batch),
            max_length=384,
            truncation="only_first",
            padding=True,
            return_tensors="pt",
        ).to(device)
        logits = model(**inputs).logits.float()
        log_prob = F.log_softmax(logits, dim=-1)[:, entailment].reshape(-1, 2)
        chunks.append((log_prob[:, 1] - log_prob[:, 0]).cpu().numpy())
    values = np.concatenate(chunks)
    save_array(file, values)
    return values


def external_score(name, split, device, model=None):
    if name.startswith("nli-"):
        scores = nli_scores(split, device)
        return scores, probabilities(scores)
    vectors = embedding_vectors(split, device)
    if name == "e5-lr":
        if model is None:
            model = joblib.load(RESULTS / name / "baseline.joblib")
        p = model.predict_proba(e5_features(vectors))[:, 1]
        return p, p
    if name not in EXTERNAL:
        raise ValueError(f"Unknown external baseline {name}")
    other = vectors[:, 2] if name == "cosine-current-previous" else vectors[:, 0]
    return 1 - np.einsum("ij,ij->i", vectors[:, 1], other), None


def run_validation(device):
    y, sources = split_rows("validation")
    for name in EXTERNAL:
        path = RESULTS / name / "metrics.json"
        if path.exists() and json.loads(path.read_text())["status"] == "complete":
            continue
        model = None
        started = perf_counter()
        if name == "e5-lr":
            train = embedding_vectors("train", device)
            model = LogisticRegression(C=2, max_iter=500, random_state=42, solver="liblinear")
            model.fit(e5_features(train), split_rows("train")[0])
            path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, path.parent / "baseline.joblib")
        score, p = external_score(name, "validation", device, model)
        threshold = 0.0 if name == "nli-zero-shot" else at_best_threshold(y, score, sources)[0]
        log_result(
            name,
            dict(
                seed=42,
                model=NLI if name.startswith("nli") else E5,
                revision=NLI_REV if name.startswith("nli") else E5_REV,
            ),
            dict(
                threshold=threshold,
                validation=describe(y, score, sources, threshold, p),
                train_seconds=perf_counter() - started,
            ),
            final=True,
        )
        print(f"Finished {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".encoder.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_validation(args.device)
