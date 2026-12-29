"""Frozen abstention thresholds and held-out risk–coverage diagnostics."""

import numpy as np

from .metrics import SOURCES

TARGET_COVERAGES = (1.0, 0.95, 0.90, 0.80, 0.70)


def confidence(probability, threshold):
    """Normalize distance to the decision boundary on the predicted side."""
    if not 0 < threshold < 1:
        raise ValueError("Selective classification requires an interior decision threshold")
    p = np.asarray(probability, dtype=np.float64)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Confidence requires calibrated probabilities in [0, 1]")
    return np.where(p >= threshold, (p - threshold) / (1 - threshold), (threshold - p) / threshold)


def freeze_selective(probability, threshold):
    """Choose one threshold for each coverage on the pooled calibration examples."""
    values = np.sort(confidence(probability, threshold))[::-1]
    return dict(
        measure="side_normalized_calibrated_margin",
        ties="stable input order for ranked summaries; inclusive for fixed cutoffs",
        cutoffs=[
            dict(
                target=coverage,
                confidence=0.0
                if coverage == 1
                else float(values[int(np.ceil(coverage * len(values))) - 1]),
            )
            for coverage in TARGET_COVERAGES
        ],
    )


def metrics(y, prediction, keep, target):
    size = int(np.sum(keep))
    yt = y[keep]
    pred = prediction[keep]
    tp = int(np.sum((yt == 1) & pred))
    errors = int(np.sum((yt == 1) != pred))
    return dict(
        target=target,
        n=size,
        coverage=size / len(y),
        accuracy=1 - errors / size if size else None,
        error_rate=errors / size if size else None,
        f1=2 * tp / (2 * tp + errors) if 2 * tp + errors else 0.0,
    )


def evaluate_selective(y, prediction, probability, sources, threshold, protocol):
    conf = confidence(probability, threshold)
    eligible = y >= 0
    by_source = {}
    for source in ("all", *SOURCES):
        mask = eligible if source == "all" else eligible & (sources == source)
        yt, pred, c = y[mask], prediction[mask], conf[mask]
        order = np.argsort(-c, kind="stable")
        cumulative_errors = np.cumsum((yt[order] == 1) != pred[order])
        sizes = np.unique(np.ceil(np.linspace(0.01, 1, 100) * len(yt)).astype(int))
        ranked, fixed = [], []
        for cutoff in protocol["cutoffs"]:
            target = cutoff["target"]
            keep = np.zeros(len(yt), dtype=bool)
            keep[order[: int(np.ceil(target * len(yt)))]] = True
            ranked.append(metrics(yt, pred, keep, target))
            fixed.append(metrics(yt, pred, c >= cutoff["confidence"], target))
        by_source[source] = dict(
            ranked=ranked,
            fixed=fixed,
            curve=[
                dict(coverage=float(n / len(yt)), risk=float(cumulative_errors[n - 1] / n))
                for n in sizes
            ],
        )

    cutoff_90 = next(item["confidence"] for item in protocol["cutoffs"] if item["target"] == 0.90)
    distributions = {}
    for name, mask in (("labeled", eligible), ("ambiguous", ~eligible)):
        values = conf[mask]
        if not len(values):
            continue
        distributions[name] = dict(
            n=len(values),
            p10=float(np.quantile(values, 0.1)),
            median=float(np.median(values)),
            p90=float(np.quantile(values, 0.9)),
            rejected_at_90=float(np.mean(values < cutoff_90)),
            histogram=np.histogram(values, bins=np.linspace(0, 1, 11))[0].tolist(),
        )
    return dict(by_source=by_source, distributions=distributions, protocol=protocol)
