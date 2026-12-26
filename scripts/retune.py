"""Retune from the simulated decisions of one stored loop run (validation days only).

  uv run python scripts/retune.py --run-id loop-20261226T120000-triage-v2

Prints the allowlist, the re-swept score threshold, the confidence refit (a separate
comparison; the policy default stays 0.9), the shadow-mode agreement gate and the worked
examples block for triage-v3. Reads only; makes no LLM call and changes no config.
"""

from __future__ import annotations

import argparse
import sys

import duckdb

from cerberus.agent.tools import create_agent_views
from cerberus.config import load_settings
from cerberus.db import create_events_view
from cerberus.features.users import resolve_users
from cerberus.feedback.loop import load_loop_rows, load_simulated, validation_ids
from cerberus.feedback.retune import load_windows, retune
from cerberus.feedback.simulate import incident_truth


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True, help="the triage-v2 run id the decisions are on")
    args = ap.parse_args(argv)
    con = duckdb.connect(str(settings.paths.database), read_only=True)
    create_events_view(con, [settings.paths.processed_lanl])
    resolve_users(con)
    create_agent_views(con)
    end_day = settings.scoring.validation_end_day
    rows = load_loop_rows(con, args.run_id)
    rows = [r for r in rows if r.incident_id in set(validation_ids(con, rows, "lanl", end_day))]
    decisions = load_simulated(con, args.run_id)
    if not decisions:
        print(f"No simulated decisions for run {args.run_id}: run simulate_analyst.py first.")
        return 1
    truth = incident_truth(con, [r.incident_id for r in rows])
    r = retune(
        con,
        "lanl",
        load_windows(con, "lanl"),
        rows,
        decisions,
        truth,
        settings.policy,
        settings.feedback,
        settings.scoring.target_recall,
        end_day,
    )
    print("NOTE: learned from simulated decisions (labels): a best case.")
    print(f"Allowlist ({len(r.allowlist)} pairs):")
    for e in r.allowlist:
        print(
            f"  {e.user} -> {e.dst_host} (from {e.incident_id}, active after day {e.learned_day})"
        )
    print(f"Suppressed windows: {len(r.suppressed)}")
    print(
        f"Score threshold {r.before.threshold:.4f} -> {r.after.threshold:.4f}; "
        f"test recall {r.before.test.recall:.1%} -> {r.after.test.recall:.1%}"
    )
    c = r.confidence
    print(
        f"Confidence refit: {c.threshold} (default {settings.policy.confidence_threshold} kept); "
        f"would close {c.would_close_default} -> {c.would_close_refit} of {c.n_cases}"
    )
    for name, ag in (("default", r.agreement_default), ("refit", r.agreement_refit)):
        if ag:
            print(
                f"Agreement gate ({name}): {ag.agreed}/{ag.n}, needs {ag.window} -> "
                f"{'MET' if ag.met else 'NOT MET'}"
            )
    print(f"Worked examples ({len(r.examples)}):\n{r.examples_text or '(none)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
