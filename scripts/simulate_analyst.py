"""Play the simulated analyst on the validation-day verdicts of one stored loop run.

  uv run python scripts/simulate_analyst.py --run-id loop-20261226T120000-triage-v2 [--dry-run]

run_loop.py already does this as part of the loop; this script re-runs that one step on
stored verdicts (``loop_verdicts``), e.g. after changing the rule. It makes no LLM call.
The simulated analyst answers from the labels: a best case, not a real analyst. Its rows
are written with ``is_simulated`` and never appear in ``current_decisions`` or the queue.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime

import duckdb

from cerberus.config import load_settings
from cerberus.db import create_events_view
from cerberus.feedback.loop import load_loop_rows, validation_ids
from cerberus.feedback.simulate import simulate
from cerberus.queue.store import ensure_decisions


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-id", required=True, help="a triage-v2 run id in loop_verdicts")
    ap.add_argument("--dry-run", action="store_true", help="print, don't write")
    args = ap.parse_args(argv)
    con = duckdb.connect(str(settings.paths.database), read_only=args.dry_run)
    create_events_view(con, [settings.paths.processed_lanl])
    rows = load_loop_rows(con, args.run_id)
    val = validation_ids(con, rows, "lanl", settings.scoring.validation_end_day)
    rows = [r for r in rows if r.incident_id in set(val)]
    if not rows:
        print(f"No validation-day loop verdicts for run {args.run_id}.")
        return 1
    if not args.dry_run:
        ensure_decisions(con)
    out = simulate(con, rows, settings.feedback, datetime.now(UTC), write=not args.dry_run)
    print("NOTE: answers from the labels (best case, not a real analyst).")
    for d in out:
        print(
            f"  {d.incident_id:<13} agent {d.agent_verdict or '-':<11} -> {d.action:<9} "
            f"{d.final_verdict:<10} {d.reason_code or '-':<24} {d.seconds_on_alert:5.1f}s"
        )
    print(f"{len(out)} decisions {'(dry run, not written)' if args.dry_run else 'written'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
