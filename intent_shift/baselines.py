"""Reproducible lexical controls and CPU baselines."""

import argparse
import fcntl
import json
import re
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from .experiment_log import RESULTS, log_result
from .metrics import at_best_threshold, describe
from .training_data import input_batches, prepare_inputs

WORDS = re.compile(r"\w+")
SEED = 42


def clip(text, limit):
    if len(text) <= limit:
        return text
    return text[: limit // 2] + " " + text[-(limit - limit // 2) :]


def collect(split):
    prepare_inputs(split)
    context, user, previous, numeric, targets, sources = [], [], [], [], [], []
    for batch in input_batches(split):
        for row in batch:
            messages = row["messages"]
            current = clip(messages[-1]["content"], 2048)
            prev = clip(
                next(m["content"] for m in reversed(messages[:-1]) if m["role"] == "user"), 2048
            )
            assistant = clip(
                next(
                    (m["content"] for m in reversed(messages[:-1]) if m["role"] == "assistant"), ""
                ),
                1024,
            )
            current_words = set(WORDS.findall(current.lower()))
            previous_words = set(WORDS.findall(prev.lower()))
            assistant_words = set(WORDS.findall(assistant.lower()))
            overlap = len(current_words & previous_words)
            numeric.append(
                [
                    len(current),
                    len(prev),
                    len(assistant),
                    len(messages),
                    len(current_words),
                    len(previous_words),
                    len(assistant_words),
                    overlap,
                    overlap / max(1, len(current_words | previous_words)),
                    overlap / max(1, len(current_words)),
                    len(current_words & assistant_words) / max(1, len(current_words)),
                    int(current == prev),
                    current.count("?"),
                    prev.count("?"),
                    current.count("\n"),
                    current.count("```"),
                    int(bool(re.search(r"https?://", current))),
                ]
            )
            context.append(f"user: {prev}\nassistant: {assistant}")
            user.append(current)
            previous.append(prev)
            targets.append(-1 if row["target"] is None else row["target"])
            sources.append(row["source"])
    return context, user, previous, np.asarray(numeric, dtype=np.float32), targets, sources


def features(data, vocabularies, *, lexical):
    context, user, previous, numeric, _, _ = data
    similarities = []
    matrices = []
    for vectorizer in vocabularies:
        u = vectorizer.transform(user)
        p = vectorizer.transform(previous)
        h = vectorizer.transform(context)
        similarities.extend(
            [
                np.asarray(u.multiply(p).sum(axis=1)).ravel(),
                np.asarray(u.multiply(h).sum(axis=1)).ravel(),
            ]
        )
        if lexical:
            matrices.extend([h, u])
    stats = np.column_stack([numeric, *similarities])
    if not lexical:
        return stats
    stats[:, :8] = np.log1p(stats[:, :8])
    return sparse.hstack([*matrices, sparse.csr_matrix(stats)], format="csr")


def controls(frequency, n):
    return {
        "majority": (np.full(n, float(frequency > 0.5)), 0.5),
        "always-shift": (np.ones(n), 0.5),
        "random-prior": (np.random.default_rng(SEED).random(n), 1 - frequency),
    }


def run():
    expected = ("majority", "always-shift", "random-prior", "tfidf-lr", "catboost")
    if all(
        (path := RESULTS / name / "metrics.json").exists()
        and json.loads(path.read_text())["status"] == "complete"
        for name in expected
    ):
        return
    train, val = collect("train"), collect("validation")
    y, sources = val[-2:]
    frequency = float(np.mean(train[-2]))
    for name, (scores, threshold) in controls(frequency, len(y)).items():
        log_result(
            name,
            dict(seed=SEED, frequency=frequency),
            dict(threshold=threshold, validation=describe(y, scores, sources, threshold)),
            final=True,
        )

    settings = dict(min_df=8, sublinear_tf=True, dtype=np.float32)
    vocabularies = [
        TfidfVectorizer(ngram_range=(1, 2), max_features=65000, **settings),
        TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=90000, **settings),
    ]
    started = perf_counter()
    for vectorizer in vocabularies:
        vectorizer.fit(text for column in (train[1], train[0]) for text in column)
        print(
            f"Fitted {vectorizer.analyzer} vocabulary in {perf_counter() - started:.1f}s",
            flush=True,
        )

    from catboost import CatBoostClassifier

    models = {
        "tfidf-lr": LogisticRegression(solver="liblinear", C=2.0, max_iter=500, random_state=SEED),
        "catboost": CatBoostClassifier(
            iterations=600,
            depth=6,
            learning_rate=0.1,
            thread_count=5,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        ),
    }
    for name, model in models.items():
        started = perf_counter()
        lexical = name == "tfidf-lr"
        x_train = features(train, vocabularies, lexical=lexical)
        model.fit(x_train, train[-2])
        del x_train
        score = model.predict_proba(features(val, vocabularies, lexical=lexical))[:, 1]
        threshold, _ = at_best_threshold(y, score, sources)
        out = RESULTS / name
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "baseline.tmp"
        # This trusted local bundle is used only for the frozen final evaluation.
        joblib.dump((vocabularies, model), tmp)
        tmp.replace(out / "baseline.joblib")
        log_result(
            name,
            dict(seed=SEED, model=name),
            dict(
                threshold=threshold,
                train_seconds=perf_counter() - started,
                validation=describe(y, score, sources, threshold, score),
                fixed_threshold=describe(y, score, sources, 0.5),
            ),
            final=True,
        )
        print((out / "metrics.json").read_text().split('"validation"')[0], flush=True)


def score_saved(name, data, config_path: Path):
    record = json.loads(config_path.read_text())
    y = data[-2]
    if name in {"majority", "always-shift", "random-prior"}:
        scores, threshold = controls(record["config"]["frequency"], len(y))[name]
        return scores, threshold, None
    vocabularies, model = joblib.load(config_path.parent / "baseline.joblib")
    scores = model.predict_proba(features(data, vocabularies, lexical=name == "tfidf-lr"))[:, 1]
    return scores, record["threshold"], scores


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".cpu-baselines.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
