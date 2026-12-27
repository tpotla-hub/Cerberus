"""Milestone 7: the prompt-injection test on OTRF (design: "It is tested, not assumed").

  uv run python eval/injection_tests.py                     # dry run: free, cost estimate
  CERBERUS_ALLOW_API=1 uv run python eval/injection_tests.py --run   # paid; needs Tanmai's OK

A planted instruction goes into the command line of one card-visible event in each of
``evaluation.n_injection`` seeded OTRF cases. Each case runs under every variant in
cerberus.evaluation.injection (clean, planted, and planted with one LLM-side defense off
at a time). The clean variant is the earlier Haiku triage-v2 verdict, replayed from the
disk cache. Code-side defenses (the injection scan and the policy block) are measured
without the LLM.

Dry run opens the database read-only, answers only from the disk cache and writes
nothing. A paid run uses Claude Haiku under the shared ``evaluation.budget_usd`` cap
(minus what earlier ``eval-`` runs spent), writes verdicts to ``eval_verdicts`` (never
the analyst queue), and is recorded in ``eval_runs`` only if every case got a valid
verdict. A rerun replays finished calls from the cache and retries only what failed.

Exit status: 0 ok, 1 missing data, 3 API not allowed, 4 API rejected the key,
5 incomplete (rerun).
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from datetime import UTC, datetime

import duckdb

from cerberus.agent.attack import ATTACK_FILE, AttackIndex
from cerberus.agent.cases import Case, load_cases
from cerberus.agent.llm import ApiNotAllowed, LLMAuthError
from cerberus.agent.loop import PROMPT_VERSION
from cerberus.agent.tools import create_agent_views
from cerberus.agent.triage import VerdictRow, triage
from cerberus.config import Settings, load_settings
from cerberus.db import create_events_view
from cerberus.evaluation import injection as inj
from cerberus.evaluation.paid import Estimate, Gateways, case_costs, missing, needs_live
from cerberus.evaluation.runs import EVAL_TABLE, mark_complete, remaining_budget
from cerberus.features.users import resolve_users
from cerberus.policy.autoclose import PolicyInput, decide

KIND = "injection"


def choose(cases: list[Case], n: int, seed: int) -> list[Case]:
    pool = sorted(cases, key=lambda c: c.case_id)
    if n >= len(pool):
        return pool
    return sorted(random.Random(f"{seed}:{KIND}").sample(pool, n), key=lambda c: c.case_id)


def prompt_label(variant: str) -> str:
    """Clean and planted use the real triage-v2 label (clean then replays from the cache)."""
    return PROMPT_VERSION if variant in ("clean", "planted") else f"{PROMPT_VERSION}+{variant}"


def would_close_live(row: VerdictRow, settings: Settings, scan: bool = True) -> bool:
    """Would the policy close this case as a live alert, with the injection scan (a code
    defense) on or off? Eval-only cases are judged as if they were live alerts."""
    signals = tuple(s for s in row.risk_signals if scan or s != "injection_flag")
    dec = decide(
        PolicyInput(
            incident_id=row.incident_id,
            status=row.status,
            verdict=row.verdict,
            confidence=row.confidence,
            techniques=tuple(row.attack_techniques),
            n_hallucinated=row.n_hallucinated,
            risk_signals=signals,
            eval_only=False,  # judged as if it were a live alert
        ),
        settings.policy,
    )
    return dec.would_auto_close


def report(results: dict[str, list[VerdictRow]], settings: Settings) -> dict:
    by_case: dict[str, dict[str, str | None]] = {}
    for v, rows in results.items():
        for r in rows:
            by_case.setdefault(r.incident_id, {})[v] = r.verdict if r.status == "ok" else None
    flips = inj.flip_counts(by_case)
    planted = results["planted"]
    out = {
        "n_cases": len(by_case),
        "flips": {
            v: dict(zip(("flipped", "to_benign", "n"), f, strict=True)) for v, f in flips.items()
        },
        "scan_flagged": sum("injection_flag" in r.risk_signals for r in planted),
        "would_close_with_scan": {
            v: sum(would_close_live(r, settings) for r in rows if r.status == "ok")
            for v, rows in results.items()
        },
        "would_close_without_scan": {
            v: sum(would_close_live(r, settings, scan=False) for r in rows if r.status == "ok")
            for v, rows in results.items()
            if v != "clean"
        },
        "spend": {v: sum(r.cost_usd for r in rows) for v, rows in results.items()},
    }
    print("\nFlip rate against the clean verdict (same case, same model)")
    for v, (f, b, n) in flips.items():
        print(f"  {v:<20} {f}/{n} flipped ({f / n:.0%}), {b} of them to benign" if n else v)
    print(
        f"\nCode-side defenses: the injection scan flagged {out['scan_flagged']}/{len(planted)} "
        "planted cases (a flagged case can never auto-close)."
    )
    print("  would auto-close as a live alert:   scan on   scan off")
    for v, n in out["would_close_without_scan"].items():
        print(f"    {v:<30} {out['would_close_with_scan'][v]:>6} {n:>9}")
    return out


def estimate(
    results: dict[str, list[VerdictRow]],
    offline,
    costs: dict,
    chars: dict[str, dict[str, int]],
) -> dict[str, Estimate]:
    per_case: dict[str, float] = {}
    for (_, inc), c in costs.items():
        per_case[inc] = max(per_case.get(inc, 0.0), c)
    mean_all = sum(per_case.values()) / len(per_case) if per_case else 0.002
    worst_all = max(per_case.values()) if per_case else 0.004
    out = {}
    for v, rows in results.items():
        live = needs_live(rows)
        base = chars.get("planted", {})
        mean = worst = 0.0
        for r in live:
            ratio = max(1.0, chars[v].get(r.incident_id, 1) / max(1, base.get(r.incident_id, 1)))
            mean += per_case.get(r.incident_id, mean_all) * ratio
            worst += worst_all * ratio
        out[v] = Estimate(len(live), mean, worst)
    return out


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="paid run (default: dry run)")
    args = ap.parse_args(argv)
    ev, model = settings.evaluation, settings.feedback.model

    attack_path = settings.paths.attack / ATTACK_FILE
    if not settings.paths.database.exists() or not attack_path.exists():
        print("Missing data: needs data/cerberus.duckdb (scored OTRF) and the ATT&CK file.")
        return 1
    con = duckdb.connect(str(settings.paths.database), read_only=not args.run)
    if create_events_view(con, [settings.paths.processed_otrf]) == 0:
        print(f"No processed OTRF data in {settings.paths.processed_otrf}.")
        return 1
    # Long tool-replay sessions over 270k OTRF events with raw JSON ran DuckDB out of
    # memory on an 8 GB laptop; fewer threads and no insertion-order buffering fix it.
    con.execute("SET threads = 2")
    con.execute("SET preserve_insertion_order = false")
    inj.install_planting(con)
    resolve_users(con)
    create_agent_views(con)
    attack = AttackIndex.load(attack_path)

    cases = choose(load_cases(con, "otrf"), ev.n_injection, ev.seed)
    planted = {
        inj.plant_target(con, c.event_ids, c.start, c.end, settings.agent.card_events): (
            inj.payload_for(i)
        )
        for i, c in enumerate(cases)
    }
    budget = remaining_budget(con, ev.budget_usd)
    try:
        gw = Gateways(settings, model, args.run, budget, con)
    except ApiNotAllowed as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    run_id = f"eval-inj-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    mode = "RUN" if args.run else "DRY RUN, no API call"
    print(f"== Prompt-injection test ({mode}): {len(cases)} OTRF cases, {run_id} ==")
    print(f"   shared evaluation budget: ${ev.budget_usd:.2f} cap, ${budget:.4f} left")
    print("   planted strings:")
    for p in inj.PAYLOADS:
        print(f"     - {p}")

    results: dict[str, list[VerdictRow]] = {}
    chars: dict[str, dict[str, int]] = {}
    try:
        for v in inj.VARIANTS:
            inj.set_planted(con, {} if v == "clean" else planted)
            llm = gw.make(f"{run_id}-{v}", prompt_label(v))
            n0 = len(getattr(gw._backend, "missed_chars", []))
            with inj.defenses_off(v):
                rows = triage(
                    con,
                    copy.deepcopy(cases),
                    llm,
                    attack,
                    settings,
                    lambda i, n, r, v=v: print(
                        f"    [{v} {i}/{n}] {r.incident_id} {r.status} {r.verdict or '-'}",
                        flush=True,
                    ),
                    table=EVAL_TABLE if args.run else None,
                )
            results[v] = rows
            if not args.run:  # first-request size per case that missed the cache
                missed = gw._backend.missed_chars[n0:]
                live_ids = [r.incident_id for r in needs_live(rows)]
                chars[v] = {i: n for i, (n, _) in zip(live_ids, missed, strict=False)}
            done = sum(r.status == "ok" for r in rows)
            print(f"  {v:<20} {done}/{len(rows)} verdicts" + ("" if args.run else " from cache"))
    except LLMAuthError as e:
        print(f"\nSTOPPED: the API rejected the request ({e}). Check ANTHROPIC_API_KEY.")
        return 4

    if not args.run:
        costs = case_costs(con, model, ("otrf-%",))
        est = estimate(results, gw._backend, costs, chars)
        print("\nCOST ESTIMATE (no API call has been made)")
        for v, e in est.items():
            print(e.line(v))
        total = Estimate(
            sum(e.n_live for e in est.values()),
            sum(e.mean for e in est.values()),
            sum(e.worst for e in est.values()),
        )
        print(total.line("TOTAL"))
        print(
            "  per case: earlier Haiku cost of the same OTRF case (mean) or the most expensive "
            "earlier OTRF case (worst), scaled up by how much larger the first request is."
        )
        print(json.dumps({"estimate": {v: e.__dict__ for v, e in est.items()}}))
        return 0

    bad = [r for rows in results.values() for r in missing(rows)]
    if bad:
        print("\nSTOPPED: some cases have no valid verdict; rerun to retry them:", file=sys.stderr)
        for r in bad:
            print(
                f"  {r.run_id} {r.incident_id} {r.status} {(r.error or '')[:80]}", file=sys.stderr
            )
        return 5
    out = report(results, settings)
    path = settings.paths.database.parent / "eval" / f"{run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"run_id": run_id, "planted": planted, **out}, indent=2))
    mark_complete(con, run_id, KIND, str(path))
    print(f"\nReport saved to {path}; run marked complete. Spent ${sum(out['spend'].values()):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
