"""Turn component scores into one anomaly score and pick thresholds.

Both components are mapped to their percentile rank among the fit windows, which puts
them on one [0, 1] scale, then mixed: anomaly = w * baseline_pct + (1 - w) * iforest_pct.

Recall counts red-team *events*: the share of labeled events that sit in an alerted
window. Precision is per window: the share of alerted windows holding a labeled event.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def percentile_against(reference: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Share of reference values <= each value, in [0, 1]."""
    ref = np.sort(np.asarray(reference, dtype="float64"))
    if ref.size == 0:
        raise ValueError("empty reference distribution")
    return np.searchsorted(ref, np.asarray(values, dtype="float64"), side="right") / ref.size


def combine(baseline_pct: np.ndarray, iforest_pct: np.ndarray, weight: float) -> np.ndarray:
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"weight must be in [0, 1], got {weight}")
    return weight * np.asarray(baseline_pct) + (1.0 - weight) * np.asarray(iforest_pct)


@dataclass(frozen=True)
class AtThreshold:
    threshold: float
    alerts: int
    windows: int
    recall: float  # event-level
    precision: float  # window-level
    labeled_events: int

    @property
    def volume_reduction(self) -> float:
        return 1.0 - self.alerts / self.windows if self.windows else 0.0


def evaluate_at(scores: np.ndarray, n_labeled: np.ndarray, threshold: float) -> AtThreshold:
    scores, n_labeled = np.asarray(scores), np.asarray(n_labeled)
    alerted = scores >= threshold
    total = int(n_labeled.sum())
    caught = int(n_labeled[alerted].sum())
    n_alerts = int(alerted.sum())
    return AtThreshold(
        threshold=float(threshold),
        alerts=n_alerts,
        windows=int(scores.size),
        recall=caught / total if total else float("nan"),
        precision=int((n_labeled[alerted] > 0).sum()) / n_alerts if n_alerts else float("nan"),
        labeled_events=total,
    )


def threshold_for_recall(scores: np.ndarray, n_labeled: np.ndarray, target: float) -> float:
    """The highest threshold whose event-level recall is at least ``target``."""
    scores, n_labeled = np.asarray(scores, dtype="float64"), np.asarray(n_labeled)
    total = n_labeled.sum()
    if total == 0:
        raise ValueError("no labeled events: recall is undefined")
    order = np.argsort(-scores, kind="stable")
    caught = np.cumsum(n_labeled[order])
    i = int(np.argmax(caught >= target * total - 1e-9))
    return float(scores[order][i])


def threshold_for_quantile(scores: np.ndarray, quantile: float) -> float:
    """Threshold that alerts on roughly the top (1 - quantile) share of windows."""
    return float(np.quantile(np.asarray(scores, dtype="float64"), quantile, method="higher"))


def choose_weight(
    baseline_pct: np.ndarray,
    iforest_pct: np.ndarray,
    n_labeled: np.ndarray,
    grid: list[float],
    target: float,
) -> tuple[float, AtThreshold]:
    """Pick w with the best precision at the target recall (ties: w closest to 0.5)."""
    best: tuple[float, AtThreshold] | None = None
    for w in sorted(grid, key=lambda g: (abs(g - 0.5), g)):
        scores = combine(baseline_pct, iforest_pct, w)
        at = evaluate_at(scores, n_labeled, threshold_for_recall(scores, n_labeled, target))
        if best is None or at.precision > best[1].precision + 1e-12:
            best = (w, at)
    assert best is not None, "empty weight grid"
    return best
