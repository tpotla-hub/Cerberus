"""Run anomaly scoring for one source, write the alert tables, and report the results.

  uv run python scripts/evaluate_scoring.py --source otrf
  uv run python scripts/evaluate_scoring.py --source lanl   # once data/raw/lanl/ is ingested

Exit status: 0 ok, 1 no data, 2 stopped because a LANL split is too lopsided to tune on.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import duckdb

from cerberus.config import Settings, load_settings
from cerberus.db import create_events_view
from cerberus.ingest.otrf import parse_metadata
from cerberus.ingest.otrf_datasets import DATASETS
from cerberus.scoring.pipeline import (
    ScoringRun,
    SplitImbalanceError,
    dataset_best_ranks,
    run_scoring,
)

COVERAGE_NOTE = """\
NOTE: OTRF results are a COVERAGE CHECK, not detection performance.
  * OTRF has no benign period: the global baseline and the Isolation Forest are fit on
    all OTRF windows, including the windows they then score.
  * Every dataset is an attack simulation mixed with background activity, and labels
    are dataset-level ATT&CK techniques, so there are no per-event true/false positives.
  * "Covered" means the dataset raised at least one alert under the top-share rule. It
    says the scorer reacts to that dataset, not that it found the attack events."""


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{x:6.1%}"  # x != x: NaN


def _header(run: ScoringRun, settings: Settings) -> None:
    w = run.windows
    print(
        f"Windows        {len(w):,}  ({w['user'].nunique():,} users, "
        f"{settings.features.window_seconds}s windows, fit set {run.n_fit:,})"
    )
    o = run.user_origin
    if run.source == "otrf":
        print(
            f"Event users    from event {o.get('event', 0):,}, recovered by process GUID "
            f"{o.get('process_guid', 0):,}, still none {o.get('none', 0):,} (left out)"
        )
    if settings.features.drop_machine_accounts:
        ev, win = run.machine_dropped
        print(f"Machine accts  dropped {win:,} windows / {ev:,} events (user ending in '$')")
    src = w["baseline_source"].value_counts().to_dict()
    print(
        f"Baselines      per-user {src.get('user', 0):,} windows, "
        f"global fallback {src.get('global', 0):,} windows"
    )


def report_otrf(run: ScoringRun, settings: Settings, raw_otrf: Path) -> None:
    sc = settings.scoring
    print("== Scoring evaluation: OTRF (COVERAGE CHECK) ==\n")
    print(COVERAGE_NOTE + "\n")
    _header(run, settings)
    print(f"Weight         w = {run.weight:.2f} (default; no per-event labels to tune it)")
    print(
        f"Threshold      anomaly >= {run.threshold:.3f} "
        f"(top {1 - sc.otrf_alert_quantile:.0%} of windows)"
    )
    n_win, n_al = len(run.windows), len(run.alerts)
    print(
        f"Alerts         {n_al:,} of {n_win:,} windows "
        f"(volume reduction {1 - n_al / n_win:.1%}), {len(run.incidents):,} incidents\n"
    )

    per_ds = run.windows.groupby("dataset_id").size()
    alerts_ds = run.alerts.groupby("dataset_id").size()
    ranks = dataset_best_ranks(run.windows)
    print("Per-dataset coverage (combined score) [coverage check]")
    print(
        f"  best rank = rank of the dataset's top window among all {n_win} windows (1 = highest),"
    )
    print(
        "  pct = share of windows scoring at or below it; alerts need the top "
        f"{1 - sc.otrf_alert_quantile:.0%}"
    )
    print(
        f"  {'dataset':<19} {'tactic':<18} {'techniques':<11} {'windows':>7} {'alerts':>6} "
        f"{'best rank':>10} {'pct':>6}  covered  title"
    )
    for ds, tactic in DATASETS.items():
        meta = parse_metadata(raw_otrf / ds / "metadata.yaml")
        n_w, n_a = int(per_ds.get(ds, 0)), int(alerts_ds.get(ds, 0))
        if ds in ranks:
            rank, n, pct = ranks[ds]
            rank_s, pct_s = f"{rank}/{n}", f"{pct:.1%}"
        else:
            rank_s, pct_s = "-", "-"
        print(
            f"  {ds:<19} {tactic:<18} {','.join(meta.technique_ids):<11} {n_w:>7} {n_a:>6} "
            f"{rank_s:>10} {pct_s:>6}  {'yes' if n_a else 'no':<7}  {meta.title}"
        )

    print("\nDatasets covered per scoring variant (same top-share rule) [coverage check]")
    for name, covered in run.coverage.items():
        print(f"  {name:<26} {len(covered & set(DATASETS)):>2} / {len(DATASETS)}")
    missed = sorted(set(DATASETS) - run.coverage[f"combined | {settings.scoring.feature_set}"])
    print(f"  not covered by combined: {', '.join(missed) if missed else 'none'}")


def _alerts_per_day(run: ScoringRun) -> None:
    """Alerts and red-team events caught per day, validation and test days only."""
    w = run.windows[run.windows["split"].isin(["validation", "test"])].copy()
    w["day"] = (w["window_start"] - datetime(1970, 1, 1)).dt.days
    w["alerted"] = w["window_id"].isin(set(run.alerts["window_id"]))
    w["caught"] = w["n_labeled"].where(w["alerted"], 0)
    per_day = w.groupby(["day", "split"], sort=True).agg(
        windows=("window_id", "size"),
        alerts=("alerted", "sum"),
        redteam=("n_labeled", "sum"),
        caught=("caught", "sum"),
    )
    print("\nAlerts per day (alerts from the combined score's validation threshold)")
    print(f"  {'day':>3} {'split':<10} {'windows':>8} {'alerts':>7} {'red-team':>8} {'caught':>7}")
    for (day, split), r in per_day.iterrows():
        print(
            f"  {day:>3} {split:<10} {r.windows:>8,} {r.alerts:>7,} {r.redteam:>8,} {r.caught:>7,}"
        )


def report_lanl(run: ScoringRun, settings: Settings) -> None:
    sc = settings.scoring
    p = run.periods
    print("== Scoring evaluation: LANL ==\n")
    _header(run, settings)
    print(
        f"Days           baseline {p.first_day}..{p.baseline_end_day - 1}, "
        f"validation {p.baseline_end_day}..{p.validation_end_day - 1}, "
        f"test {p.validation_end_day}..{p.last_day}"
    )
    total = sum(run.split_labeled.values())
    print(
        "Red-team events per split  "
        + ", ".join(f"{k} {v:,} ({v / total:.0%})" for k, v in run.split_labeled.items())
    )
    split_rule = (
        f"validation_end_day = {sc.validation_end_day} (config)"
        if sc.validation_end_day is not None
        else "post-baseline days split 50/50"
    )
    print(f"Split rule     {split_rule}")
    n_win, n_ev = run.fit_excluded
    base_ev = run.split_labeled.get("baseline", 0)
    print(
        f"Baseline fit   {run.n_fit:,} windows; left out {n_win:,} baseline windows holding "
        f"{n_ev:,} of {base_ev:,} baseline-day red-team events"
        + (" (all of them)" if n_ev == base_ev else " (NOT ALL: check)")
    )
    weights = ", ".join(f"{fs} {w:.2f}" for fs, w in run.weights.items())
    print(
        f"Weights        {weights} (best validation precision at "
        f"{sc.target_recall:.0%} recall over {sc.weight_grid})"
    )
    print(
        f"Alerts from    combined | {sc.feature_set}: anomaly >= {run.threshold:.4f} "
        "(chosen on validation)\n"
    )
    print("Feature selection (all vs no_shares) is decided on the VALIDATION columns.")

    print(f"Test days, threshold chosen on validation for {sc.target_recall:.0%} event recall")
    print(
        f"  {'variant':<26} {'thr':>7} {'alerts':>8} {'windows':>9} {'recall':>7} "
        f"{'precision':>9} {'reduction':>9}   {'val recall':>10} {'val prec':>9}"
    )
    for name, (val, test) in run.variants.items():
        print(
            f"  {name:<26} {test.threshold:>7.4f} {test.alerts:>8,} {test.windows:>9,} "
            f"{_pct(test.recall):>7} {_pct(test.precision):>9} "
            f"{_pct(test.volume_reduction):>9}   {_pct(val.recall):>10} {_pct(val.precision):>9}"
        )
    _alerts_per_day(run)
    print(
        f"\nAlerts written  {len(run.alerts):,} (validation + test), "
        f"{len(run.incidents):,} incidents"
    )
    print("Recall moves in big steps with few red-team events; bootstrap CIs come in M3/M7.")


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["otrf", "lanl"], required=True)
    ap.add_argument("--no-write", action="store_true", help="don't write the DuckDB tables")
    args = ap.parse_args(argv)

    processed = {"otrf": settings.paths.processed_otrf, "lanl": settings.paths.processed_lanl}
    settings.paths.database.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(settings.paths.database))
    if create_events_view(con, [processed[args.source]]) == 0:
        hint = {
            "lanl": "put auth.txt.gz and redteam.txt.gz in data/raw/lanl/, then run "
            "`uv run python -m cerberus.ingest.lanl`",
            "otrf": "run scripts/download_otrf.py and `uv run python -m cerberus.ingest.otrf`",
        }[args.source]
        print(f"No processed {args.source} data in {processed[args.source]}: {hint}.")
        return 1
    try:
        run = run_scoring(con, args.source, settings, write=not args.no_write)
    except SplitImbalanceError as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 2
    if args.source == "otrf":
        report_otrf(run, settings, settings.paths.raw_otrf)
    else:
        report_lanl(run, settings)
    if not args.no_write:
        print(f"\nTables windows, alerts, incidents updated in {settings.paths.database}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
