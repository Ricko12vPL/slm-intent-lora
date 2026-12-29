"""Accuracy, macro-F1, bootstrap intervals, exact McNemar and Holm (PROTOCOL.md, section 10).

Predictions and gold labels are sequences of label strings of equal length. A
prediction may be None (an invalid output). It counts as wrong. In macro-F1 it
is a false negative for the gold label and a false positive for no label.
"""

from collections.abc import Callable, Sequence
from math import comb

import numpy as np
from sklearn.metrics import f1_score

from slm_intent_lora.labels import LABELS

RESAMPLES = 10_000
SEED = 0

INVALID = "__invalid__"  # stands in for None; not one of the 77 labels

Pred = str | None
Metric = Callable[[Sequence[str], Sequence[Pred]], float]


def with_invalid(pred: Sequence[Pred]) -> list[str]:
    return [INVALID if p is None else p for p in pred]


def accuracy(gold: Sequence[str], pred: Sequence[Pred]) -> float:
    if len(gold) != len(pred) or not gold:
        raise ValueError("gold and pred must be non-empty and of equal length")
    return sum(g == p for g, p in zip(gold, pred, strict=True)) / len(gold)


def macro_f1(gold: Sequence[str], pred: Sequence[Pred]) -> float:
    """Unweighted mean F1 over all 77 labels; a label never predicted nor present scores 0."""
    if len(gold) != len(pred) or not gold:
        raise ValueError("gold and pred must be non-empty and of equal length")
    return float(f1_score(gold, with_invalid(pred), labels=list(LABELS), average="macro", zero_division=0))


def resample_indices(n: int, resamples: int = RESAMPLES, seed: int = SEED) -> np.ndarray:
    """One row of n indices, drawn with replacement, per bootstrap resample."""
    return np.random.default_rng(seed).integers(0, n, size=(resamples, n))


def bootstrap_ci(
    metric: Metric, gold: Sequence[str], pred: Sequence[Pred], resamples: int = RESAMPLES
) -> tuple[float, float]:
    """Percentile 95% interval of the metric over queries."""
    g, p = np.asarray(gold), np.asarray(with_invalid(pred))
    values = [metric(g[idx].tolist(), p[idx].tolist()) for idx in resample_indices(len(g), resamples)]
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_difference_ci(
    gold: Sequence[str], pred_a: Sequence[Pred], pred_b: Sequence[Pred], resamples: int = RESAMPLES
) -> tuple[float, float, float]:
    """Accuracy of a minus accuracy of b, with a paired percentile 95% interval."""
    g = np.asarray(gold)
    right_a = np.asarray(with_invalid(pred_a)) == g
    diff = right_a.astype(float) - (np.asarray(with_invalid(pred_b)) == g).astype(float)
    means = diff[resample_indices(len(g), resamples)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def mcnemar_exact(gold: Sequence[str], pred_a: Sequence[Pred], pred_b: Sequence[Pred]) -> float:
    """Two-sided exact McNemar p-value: binomial test on the discordant pairs, success rate 1/2."""
    right_a = [p == g for g, p in zip(gold, pred_a, strict=True)]
    right_b = [p == g for g, p in zip(gold, pred_b, strict=True)]
    only_a = sum(a and not b for a, b in zip(right_a, right_b, strict=True))
    only_b = sum(b and not a for a, b in zip(right_a, right_b, strict=True))
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail: float = sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def per_label_f1(gold: Sequence[str], pred: Sequence[Pred]) -> dict[str, float]:
    """F1 of each of the 77 labels, in class-index order."""
    scores = f1_score(gold, with_invalid(pred), labels=list(LABELS), average=None, zero_division=0)
    return {label: float(s) for label, s in zip(LABELS, scores, strict=True)}
