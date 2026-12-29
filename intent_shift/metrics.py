"""Metrics shared by all binary intent shift experiments."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import average_precision_score, log_loss

SOURCES = ("wildchat", "multiwoz")


def at_best_threshold(y, scores, sources, *, selection_sources=SOURCES) -> tuple[float, float]:
    """Maximize source-mean positive F1 with an inclusive, shared threshold."""
    y, scores, sources = map(np.asarray, (y, scores, sources))
    if not len(y) or not np.isfinite(scores).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Threshold search requires finite scores and binary targets")
    order = np.argsort(-scores, kind="stable")
    scores, y, sources = scores[order], y[order], sources[order]
    boundaries = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    by_source = []
    for source in selection_sources:
        mask = sources == source
        positives = y[mask].sum()
        if not positives:
            raise ValueError(f"No positive targets for {source}")
        tp = np.cumsum(mask & (y == 1))[boundaries]
        n_predicted = np.cumsum(mask)[boundaries]
        by_source.append(2 * tp / (positives + n_predicted))
    average = np.mean(by_source, axis=0)
    # Descending thresholds resolve exact plateaus in favor of fewer positives.
    best = average.argmax()
    return float(scores[boundaries[best]]), float(average[best])


def reliability(y, probability, n_bins=15):
    y = np.asarray(y)
    p = np.asarray(probability)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    result = []
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            result.append(
                dict(
                    bin=b,
                    count=int(mask.sum()),
                    mean_p=float(p[mask].mean()),
                    observed=float(y[mask].mean()),
                )
            )
    return result


def describe(y, scores, sources, threshold, probabilities=None):
    y, scores, sources = map(np.asarray, (y, scores, sources))
    result = {}
    for source in ("all", *SOURCES):
        mask = np.ones(len(y), dtype=bool) if source == "all" else sources == source
        if not mask.any():
            continue
        yt = y[mask]
        prediction = scores[mask] >= threshold
        tp = int(np.sum((yt == 1) & prediction))
        fp = int(np.sum((yt == 0) & prediction))
        fn = int(np.sum((yt == 1) & ~prediction))
        tn = len(yt) - tp - fp - fn

        def ratio(a, b):
            return a / b if b else 0.0

        f1 = ratio(2 * tp, 2 * tp + fp + fn)
        result[source] = dict(
            n=len(yt),
            positive=tp + fn,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
            f1=f1,
            precision=ratio(tp, tp + fp),
            recall=ratio(tp, tp + fn),
            macro_f1=(f1 + ratio(2 * tn, 2 * tn + fp + fn)) / 2,
            ap=float(average_precision_score(yt, scores[mask])) if tp + fn else 0.0,
        )
        if probabilities is not None:
            p = np.asarray(probabilities)[mask]
            bins = reliability(yt, p)
            result[source].update(
                brier=float(np.mean((p - yt) ** 2)),
                log_loss=float(log_loss(yt, p, labels=[0, 1])),
                ece=sum(b["count"] * abs(b["mean_p"] - b["observed"]) for b in bins) / len(p),
                reliability=bins,
            )
    available = [result[source]["f1"] for source in SOURCES if source in result]
    if available:
        result["s"] = sum(available) / len(available)
    return result


def fit_temperature(y, logits) -> float:
    y, logits = map(lambda data: np.asarray(data, dtype=np.float64), (y, logits))

    def nll(log_temperature):
        scaled = logits * np.exp(-log_temperature)
        return float(np.mean(np.logaddexp(0, (1 - 2 * y) * scaled)))

    fit = minimize_scalar(nll, bounds=(-7, 7), method="bounded")
    if not fit.success:
        raise RuntimeError(f"Temperature fit failed: {fit.message}")
    return float(np.exp(fit.x))


def probabilities(logits, temperature=1.0):
    return expit(np.asarray(logits, dtype=np.float64) / temperature)
