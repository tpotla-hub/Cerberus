"""Score one source end to end: windows -> baselines + Isolation Forest -> alerts.

LANL: fit on baseline windows without red-team events, choose the weight and threshold
on validation (95% event recall), report on test. Stops before tuning if validation or
test holds under ``min_split_share`` of the red-team events (approved 2026-12-16).

OTRF: a coverage check, not detection performance. Global baseline and Isolation
Forest are fit on all windows, weight is the default, and the threshold alerts on the
top share of windows (approved 2026-12-16).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from cerberus.config import Settings
from cerberus.features.baselines import fit_baselines, score_baselines
from cerberus.features.users import resolution_counts
from cerberus.features.windows import Periods, build_windows, machine_account_drop, periods_for
from cerberus.scoring.alerts import build_alerts, write_results
from cerberus.scoring.combine import (
    AtThreshold,
    choose_weight,
    combine,
    evaluate_at,
    percentile_against,
    threshold_for_quantile,
    threshold_for_recall,
)
from cerberus.scoring.iforest import fit_iforest, score_iforest

SPLITS = ("baseline", "validation", "test")
# (name, weight): w = 1 is baseline only, w = 0 is Isolation Forest only
FIXED_VARIANTS = (("baseline only", 1.0), ("iforest only", 0.0))


class SplitImbalanceError(RuntimeError):
    def __init__(self, counts: dict[str, int], min_share: float) -> None:
        self.counts, self.min_share = counts, min_share
        total = sum(counts.values())
        detail = ", ".join(f"{k} {v} ({v / total:.0%})" for k, v in counts.items())
        super().__init__(
            f"red-team events per split: {detail}. Validation and test each need at least "
            f"{min_share:.0%}. Stopping before tuning, as agreed."
        )


@dataclass
class ScoringRun:
    source: str
    windows: pd.DataFrame
    alerts: pd.DataFrame
    incidents: pd.DataFrame
    weight: float
    threshold: float
    n_fit: int
    periods: Periods
    user_origin: dict[str, int]
    machine_dropped: tuple[int, int] = (0, 0)  # (events, windows)
    split_labeled: dict[str, int] = field(default_factory=dict)
    # LANL: per variant, (validation result at its own threshold, test result at it)
    variants: dict[str, tuple[AtThreshold, AtThreshold]] = field(default_factory=dict)
    # OTRF: per variant, the datasets with at least one alert at the top-share rule
    coverage: dict[str, set[str]] = field(default_factory=dict)


def split_labeled_counts(windows: pd.DataFrame) -> dict[str, int]:
    return {s: int(windows.loc[windows["split"] == s, "n_labeled"].sum()) for s in SPLITS}


def check_split_balance(counts: dict[str, int], min_share: float) -> None:
    total = sum(counts.values())
    if total == 0:
        raise ValueError("no red-team events in the LANL windows")
    if any(counts[s] / total < min_share for s in ("validation", "test")):
        raise SplitImbalanceError(counts, min_share)


def _score_components(windows: pd.DataFrame, fit_mask: np.ndarray, settings: Settings, source):
    fit = windows[fit_mask]
    per_user = settings.sources[source].per_user_baselines
    bl_model = fit_baselines(fit, settings.baseline, per_user=per_user)
    bl = score_baselines(windows, bl_model, settings.baseline)
    out = windows.copy()
    out[["baseline_score", "baseline_source", "top_features"]] = bl[
        ["baseline_score", "baseline_source", "top_features"]
    ]
    out["iforest_score"] = score_iforest(fit_iforest(fit, settings.iforest), windows)
    for comp in ("baseline", "iforest"):
        ref = out.loc[fit_mask, f"{comp}_score"].to_numpy()
        out[f"{comp}_pct"] = percentile_against(ref, out[f"{comp}_score"].to_numpy())
    return out


def run_scoring(
    con: duckdb.DuckDBPyConnection, source: str, settings: Settings, write: bool = True
) -> ScoringRun:
    """Score ``source`` from the ``events`` view on ``con``; optionally write the tables."""
    sc = settings.scoring
    periods = periods_for(con, source, settings.lanl.baseline_days)
    windows = build_windows(con, source, settings.features, periods)
    if windows.empty:
        raise ValueError(f"no {source} windows to score")
    origin = resolution_counts(con).get(source, {})
    dropped = machine_account_drop(con, source, settings.features)

    run_kw: dict = {}
    if source == "lanl":
        counts = split_labeled_counts(windows)
        check_split_balance(counts, sc.min_split_share)  # before any fitting or tuning
        fit_mask = ((windows["split"] == "baseline") & (windows["n_labeled"] == 0)).to_numpy()
        scored = _score_components(windows, fit_mask, settings, source)
        val = scored["split"] == "validation"
        test = scored["split"] == "test"
        b, i, lab = scored["baseline_pct"], scored["iforest_pct"], scored["n_labeled"]
        weight, _ = choose_weight(b[val], i[val], lab[val], sc.weight_grid, sc.target_recall)
        variants = {}
        for name, w in (*FIXED_VARIANTS, ("combined", weight)):
            s = combine(b, i, w)
            thr = threshold_for_recall(s[val], lab[val], sc.target_recall)
            variants[name] = (
                evaluate_at(s[val], lab[val], thr),
                evaluate_at(s[test], lab[test], thr),
            )
        scored["anomaly_score"] = combine(b, i, weight)
        threshold = variants["combined"][0].threshold
        alert_pool = scored[scored["split"] != "baseline"]
        run_kw = {"split_labeled": counts, "variants": variants}
    else:
        fit_mask = np.ones(len(windows), dtype=bool)
        scored = _score_components(windows, fit_mask, settings, source)
        weight = sc.default_weight
        b, i = scored["baseline_pct"], scored["iforest_pct"]
        coverage = {}
        for name, w in (*FIXED_VARIANTS, ("combined", weight)):
            s = combine(b, i, w)
            hit = s >= threshold_for_quantile(s, sc.otrf_alert_quantile)
            coverage[name] = set(scored.loc[hit, "dataset_id"].dropna())
        scored["anomaly_score"] = combine(b, i, weight)
        threshold = threshold_for_quantile(scored["anomaly_score"], sc.otrf_alert_quantile)
        alert_pool = scored
        run_kw = {"coverage": coverage}

    alerts, incidents = build_alerts(
        alert_pool, threshold, settings.features.window_seconds, sc.max_gap_windows
    )
    if write:
        write_results(con, source, {"windows": scored, "alerts": alerts, "incidents": incidents})
    return ScoringRun(
        source=source,
        windows=scored,
        alerts=alerts,
        incidents=incidents,
        weight=weight,
        threshold=threshold,
        n_fit=int(fit_mask.sum()),
        periods=periods,
        user_origin=origin,
        machine_dropped=dropped,
        **run_kw,
    )
