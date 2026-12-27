"""Confidence intervals for small samples and clustered events.

* Proportions from small samples (e.g. 0 of 20 would auto-close) use the exact
  Clopper-Pearson interval: a bootstrap of 0/20 would give the misleading [0, 0].
* Event-level recall uses a cluster bootstrap over red-team windows: red-team events
  arrive in bursts inside windows, so windows (not events) are the resampling unit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided (1 - alpha) interval for k successes out of n."""
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def recall_ci(
    labeled: np.ndarray, alerted: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(recall, lo, hi): share of labeled events in alerted windows, cluster-bootstrapped.

    ``labeled``: red-team events per window; ``alerted``: whether the window alerted.
    Only windows with labeled events matter, so those are resampled.
    """
    labeled, alerted = np.asarray(labeled), np.asarray(alerted, dtype=bool)
    m = labeled > 0
    ev, hit = labeled[m].astype(float), alerted[m]
    if ev.sum() == 0:
        return (float("nan"),) * 3
    point = float(ev[hit].sum() / ev.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(ev), size=(n_boot, len(ev)))
    caught = (ev * hit)[idx].sum(axis=1)
    total = ev[idx].sum(axis=1)
    boots = caught / total
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (point, float(lo), float(hi))


def mean_ci(
    values: np.ndarray, n_boot: int, seed: int, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, lo, hi) with a percentile bootstrap."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    boots = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (float(v.mean()), float(lo), float(hi))
