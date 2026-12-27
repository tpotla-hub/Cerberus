"""Milestone 7: the final Haiku check on a fresh LANL test sample (triage-v2, policy 0.9).

  uv run python eval/final_check.py                     # dry run: free, cost estimate
  CERBERUS_ALLOW_API=1 uv run python eval/final_check.py --run   # paid; needs Tanmai's OK

The sample is ``evaluation.n_final_redteam`` + ``n_final_other`` incidents that start on
a test day (12..29), drawn with ``evaluation.seed``. It leaves out the 40 incidents in
config/used_test_incidents.txt and any incident that already has an LLM verdict, so no
case has been seen before. Nothing is tuned on the result: prompt triage-v2, the 0.9
policy and the scoring threshold are fixed.

Verdicts go to ``eval_verdicts`` (never the analyst queue). The run shares the
``evaluation.budget_usd`` cap with the injection test, and is recorded in ``eval_runs``
only if every case got a valid verdict; a rerun retries only what failed.

Exit status: 0 ok, 1 missing data, 3 API not allowed, 4 API rejected the key,
5 incomplete (rerun).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime

import duckdb

from cerberus.agent.attack import ATTACK_FILE, AttackIndex
from cerberus.agent.cases import load_cases
from cerberus.agent.llm import ApiNotAllowed, LLMAuthError
from cerberus.agent.loop import PROMPT_VERSION
from cerberus.agent.tools import create_agent_views
from cerberus.agent.triage import VerdictRow, triage
from cerberus.config import Settings, load_settings
from cerberus.db import create_events_view
from cerberus.evaluation.paid import Estimate, Gateways, case_costs, missing, needs_live
from cerberus.evaluation.runs import EVAL_TABLE, mark_complete, remaining_budget
from cerberus.features.users import resolve_users
from cerberus.feedback.loop import funnel, incident_strata, used_test_incidents

KIND = "final_check"


def seen_incidents(con: duckdb.DuckDBPyConnection) -> set[str]:
    """Incidents with any earlier LLM verdict (queue, loop or evaluation tables)."""
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    out: set[str] = set()
    for t in ("verdicts", "loop_verdicts", EVAL_TABLE):
        if t in tables:
            out |= {i for (i,) in con.execute(f"SELECT DISTINCT incident_id FROM {t}").fetchall()}
    return out


def fresh_sample(
    strata: dict[str, tuple[str, bool]],
    exclude: set[str],
    n_red: int,
    n_other: int,
    seed: int,
) -> dict[str, bool]:
    """incident -> red-team, a seeded sample of unseen test-day incidents."""
    out: dict[str, bool] = {}
    for red, n in ((True, n_red), (False, n_other)):
        pool = sorted(i for i, s in strata.items() if s == ("test", red) and i not in exclude)
        pick = pool if n >= len(pool) else random.Random(f"{seed}:{KIND}:{red}").sample(pool, n)
        out.update(dict.fromkeys(pick, red))
    return dict(sorted(out.items()))


def summarize(rows: list[VerdictRow], truth: dict[str, bool], settings: Settings) -> dict:

    f = funnel("final check, triage-v2 @ 0.9", rows, truth, dict.fromkeys(truth, True), settings)
    by: dict[str, dict[str, int]] = {"redteam": {}, "other": {}}
    for r in rows:
        k = "redteam" if truth[r.incident_id] else "other"
        by[k][r.verdict or r.status] = by[k].get(r.verdict or r.status, 0) + 1
    out = {
        "n_redteam": f.n_redteam,
        "n_other": f.n_other,
        "verdicts": by,
        "would_close": {"redteam": f.would_close[0], "other": f.would_close[1]},
        "reach_analyst": {"redteam": f.reach_analyst[0], "other": f.reach_analyst[1]},
        "cost_usd": sum(r.cost_usd for r in rows),
        "llm_calls": sum(r.llm_calls for r in rows),
    }
    print(f"\nVerdicts: red team {by['redteam']}; other {by['other']}")
    print(
        f"Would auto-close at 0.9: red team {f.would_close[0]}/{f.n_redteam}, "
        f"other {f.would_close[1]}/{f.n_other}"
    )
    print(
        f"Reach an analyst: red team {f.reach_analyst[0]}/{f.n_redteam}, "
        f"other {f.reach_analyst[1]}/{f.n_other}"
    )
    return out


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="paid run (default: dry run)")
    args = ap.parse_args(argv)
    ev, model = settings.evaluation, settings.feedback.model

    attack_path = settings.paths.attack / ATTACK_FILE
    if not settings.paths.database.exists() or not attack_path.exists():
        print("Missing data: needs data/cerberus.duckdb (scored LANL) and the ATT&CK file.")
        return 1
    con = duckdb.connect(str(settings.paths.database), read_only=not args.run)
    if create_events_view(con, [settings.paths.processed_lanl]) == 0:
        print(f"No processed LANL data in {settings.paths.processed_lanl}.")
        return 1
    resolve_users(con)
    create_agent_views(con)
    attack = AttackIndex.load(attack_path)

    strata = incident_strata(con, "lanl", settings.scoring.validation_end_day)
    used = set(used_test_incidents())
    seen = seen_incidents(con)
    truth = fresh_sample(strata, used | seen, ev.n_final_redteam, ev.n_final_other, ev.seed)
    budget = remaining_budget(con, ev.budget_usd)
    try:
        gw = Gateways(settings, model, args.run, budget, con)
    except ApiNotAllowed as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    run_id = f"eval-final-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    mode = "RUN" if args.run else "DRY RUN, no API call"
    n_test_red = sum(1 for s in strata.values() if s == ("test", True))
    print(f"== Final check ({mode}): {len(truth)} fresh LANL test incidents, {run_id} ==")
    print(
        f"   pool: test-day incidents {sum(s[0] == 'test' for s in strata.values())} "
        f"({n_test_red} red-team); excluded {len(used)} used + {len(seen - used)} other seen"
    )
    print(f"   shared evaluation budget: ${ev.budget_usd:.2f} cap, ${budget:.4f} left")

    cases = load_cases(con, "lanl", list(truth))
    llm = gw.make(f"{run_id}-{PROMPT_VERSION}", PROMPT_VERSION)

    def progress(i, n, r):
        if args.run:
            print(f"  [{i}/{n}] {r.incident_id} {r.status} {r.verdict or '-'}", flush=True)

    try:
        rows = triage(
            con,
            cases,
            llm,
            attack,
            settings,
            progress,
            table=EVAL_TABLE if args.run else None,
        )
    except LLMAuthError as e:
        print(f"\nSTOPPED: the API rejected the request ({e}). Check ANTHROPIC_API_KEY.")
        return 4

    if not args.run:
        costs = list(case_costs(con, model, ("lanl-%", "loop-%-triage-v2")).values())
        mean = sum(costs) / len(costs)
        n = len(needs_live(rows))
        est = Estimate(n, n * mean, n * max(costs))
        print("\nCOST ESTIMATE (no API call has been made)")
        print(est.line("final check (triage-v2)"))
        print(
            f"  per case from {len(costs)} earlier LANL Haiku triage-v2 cases: "
            f"mean ${mean:.4f}, max ${max(costs):.4f}"
        )
        print(json.dumps({"estimate": est.__dict__, "n_sample": len(truth)}))
        return 0

    bad = missing(rows)
    if bad:
        print("\nSTOPPED: some cases have no valid verdict; rerun to retry them:", file=sys.stderr)
        for r in bad:
            print(f"  {r.incident_id} {r.status} {(r.error or '')[:80]}", file=sys.stderr)
        return 5
    out = summarize(rows, truth, settings)
    path = settings.paths.database.parent / "eval" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id, "sample": truth, **out}, indent=2))
    mark_complete(con, run_id, KIND, str(path))
    print(f"\nReport saved to {path}; run marked complete. Spent ${out['cost_usd']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
