"""Milestone 6: one full feedback loop on LANL, and its cost estimate.

  uv run python scripts/run_loop.py                 # plan: free dry run + cost estimate
  CERBERUS_ALLOW_API=1 uv run python scripts/run_loop.py --run   # paid; needs Tanmai's OK

Plan mode opens the database read-only and replays the loop with a backend that can
only answer from the disk cache: cached cases run for free, every other case is counted
as needing live calls, and nothing is written. Run mode uses the model in
``[feedback]`` (Claude Haiku) under the ``feedback.budget_usd`` hard cap for the whole
loop, writes verdicts to ``loop_verdicts`` (never the analyst queue) and simulated
decisions to ``decisions`` (``is_simulated``), and saves a JSON report in ``data/loop/``.

A run stops at the first 401/403 from the API (bad key or no permission), and stops
before the simulated analyst, the retune or the report if any case has no valid verdict.
Finished calls stay in the disk cache and errored calls are never cached, so a rerun
replays what succeeded for free and retries only what failed. Only a run that finishes
is recorded in ``loop_runs``; the other scripts ignore runs that are not.

Exit status: 0 ok, 1 missing data, 3 API not allowed, 4 API rejected the key (401/403),
5 incomplete: some case has no valid verdict (rerun).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from datetime import UTC, datetime

import duckdb

from cerberus.agent.attack import ATTACK_FILE, AttackIndex
from cerberus.agent.llm import (
    CACHE_READ_FACTOR,
    CACHE_WRITE_FACTOR,
    ApiNotAllowed,
    LLMAuthError,
    LLMError,
    LLMGateway,
    LLMRequest,
    LLMResponse,
    make_backend,
)
from cerberus.agent.tools import create_agent_views
from cerberus.config import Settings, load_settings
from cerberus.db import create_events_view
from cerberus.features.users import resolve_users
from cerberus.feedback.loop import (
    LOOP_TABLE,
    IncompleteRun,
    LoopResult,
    mark_complete,
    run_loop,
)
from cerberus.queue.store import ensure_decisions

NOTE = """\
NOTE: the simulated analyst answers from the LANL red-team labels. It never misses an
attack and never clears a false positive by mistake, so every number that depends on
it (allowlist, worked examples, confidence refit) is a BEST CASE, not a real analyst.
All before/after numbers are on test days 12..29; the retune saw validation days only."""


class CacheOnlyBackend:
    """Answers nothing: with the gateway's disk cache in front, only cached calls succeed."""

    name = "anthropic"

    def __init__(self, model: str) -> None:
        self.model = model
        self.misses = 0

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.misses += 1
        raise LLMError("cache miss: needs a live call")


def historical_case_costs(con: duckdb.DuckDBPyConnection, model: str) -> list[float]:
    """Cost of each earlier LANL case on this model (live calls only)."""
    return [
        float(c)
        for (c,) in con.execute(
            "SELECT sum(cost_usd) FROM llm_calls WHERE model = ? AND run_id LIKE 'lanl-%' "
            "AND NOT cache_hit AND error IS NULL GROUP BY run_id, incident_id",
            [model],
        ).fetchall()
    ]


def _pct(n: int, d: int) -> str:
    return f"{n / d:.1%}" if d else "n/a"


def print_report(res: LoopResult, settings: Settings, plan: bool) -> None:
    s, rt = res.sample, res.retune
    print(NOTE + "\n")
    print("Sample (seeded, fixed)")
    for k, v in s.pools.items():
        print(f"  pool {k:<22} {v:>6}")
    print(
        f"  validation {len(s.validation)}, test {len(s.test)}; "
        f"{len(s.reused)} reuse earlier Haiku triage-v2 verdicts"
    )
    print("\nSimulated analyst (validation sample)")
    acts: dict[tuple, int] = {}
    for d in res.decisions:
        k = (d.action, d.final_verdict, d.reason_code)
        acts[k] = acts.get(k, 0) + 1
    for (a, f, r), n in sorted(acts.items(), key=str):
        print(f"  {a:<9} -> {f:<10} {r or '-':<24} {n:>3}")
    w, wo = res.sim_seconds
    print(f"  simulated seconds per incident: {w:.1f} with the agent's summary, {wo:.1f} without")

    print("\nRetune (validation days only)")
    print(
        f"  allowlist: {len(rt.allowlist)} (user, dst_host) pairs from "
        f"{len({e.incident_id for e in rt.allowlist})} known_admin_task incidents; "
        f"suppresses {len(rt.suppressed)} validation/test windows"
    )
    print(
        f"  score threshold: {rt.before.threshold:.4f} -> {rt.after.threshold:.4f} "
        f"(validation recall {rt.before.validation.recall:.1%} -> {rt.after.validation.recall:.1%})"
    )
    c = rt.confidence
    print(
        f"  confidence threshold: default {settings.policy.confidence_threshold} kept; refit "
        f"{'none possible' if c.threshold is None else f'{c.threshold:.2f}'} "
        f"(lowest value on [{c.grid_min:.2f}, 0.99] closing no red-team case among "
        f"{c.n_redteam} in the validation sample; red-team benign confidences "
        f"{list(c.redteam_benign_conf) or 'none'})"
    )
    print(
        f"  would auto-close on the validation sample: {c.would_close_default} at the default, "
        f"{c.would_close_refit} at the refit (in-sample: the refit was chosen on these cases)"
    )
    for name, ag in (("default", rt.agreement_default), ("refit", rt.agreement_refit)):
        if ag is None:
            continue
        status = "MET" if ag.met else "NOT MET"
        print(
            f"  agreement gate at {name} {ag.threshold:.2f}: {ag.agreed}/{ag.n} would-close "
            f"cases agreed; needs {ag.rate_needed:.0%} over {ag.window} -> {status}"
            + ("" if ag.n >= ag.window else f" (only {ag.n} decisions, {ag.window} needed)")
        )
    print(f"  worked examples: {len(rt.examples)} (validation corrections, names removed)")

    print("\nScoring on test days (all windows; no LLM)")
    print(
        f"  {'':<10}{'thresh':>8}{'recall':>9}{'alerts':>9}{'FP alerts':>11}"
        f"{'incid.':>8}{'FP inc.':>9}"
    )
    for name, st in (("before", res.scoring_before), ("after", res.scoring_after)):
        print(
            f"  {name:<10}{st.threshold:>8.4f}{st.recall:>9.1%}{st.alerts:>9,}{st.fp_alerts:>11,}"
            f"{st.incidents:>8,}{st.fp_incidents:>9,}"
        )
    b, a = res.scoring_before, res.scoring_after
    print(
        f"  red-team events caught {b.caught}/{b.labeled} -> {a.caught}/{a.labeled}; "
        f"FP incident reduction {1 - a.fp_incidents / b.fp_incidents:.1%}"
        if b.fp_incidents
        else ""
    )

    print("\nAgent + policy on the fixed test sample (shadow mode set aside: 'closes' = would)")
    print(f"  {'stage':<40}{'valid':>6}{'drop RT/oth':>13}{'close RT/oth':>14}{'reach RT/oth':>14}")
    for f in res.funnels:
        print(
            f"  {f.name:<40}{f.valid:>6}"
            f"{f'{f.dropped_by_scoring[0]}/{f.dropped_by_scoring[1]}':>13}"
            f"{f'{f.would_close[0]}/{f.would_close[1]}':>14}"
            f"{f'{f.reach_analyst[0]}/{f.reach_analyst[1]}':>14}"
        )
        print(f"  {'':<40}verdicts {f.verdicts}")
    f0 = res.funnels[0]
    print(f"  sample: {f0.n_redteam} red-team, {f0.n_other} other. RT dropped or closed = a miss.")

    h = res.human
    print("\nTanmai's decisions (evaluation only, not used by the retune)")
    print(
        f"  {h.n} incidents (excluding {', '.join(h.excluded)}: navigation-bug row); LANL "
        f"{h.lanl}, of which {h.lanl_redteam} red-team; red-team cleared as benign: "
        f"{h.redteam_cleared_benign or 'none'}; other: {h.other_cleared_benign} cleared, "
        f"{h.other_kept_or_escalated} kept suspicious/malicious or escalated"
    )

    print("\nLLM")
    for g in res.gateways:
        hits = sum(c.cache_hit for c in g.calls)
        print(
            f"  {g.prompt_version}: {len(g.calls)} calls ({hits} from cache), "
            f"spent ${g.spent_usd:.4f}"
        )
    if plan:
        print("  (plan mode: cases that needed a live call show as 'no verdict (error)')")


def estimate(res: LoopResult, costs: list[float], settings: Settings) -> None:
    def needs_live(rows):
        return [r for r in rows if r.status == "error" and "cache miss" in (r.error or "")]

    v2 = needs_live(res.val_rows) + needs_live(res.test_before)
    v3 = needs_live(res.test_after)
    price = settings.llm.prices[settings.feedback.model]
    ex = res.retune.examples_text or ""
    ex_tokens = len(ex) / 3  # chars/3 overestimates tokens
    mean = sum(costs) / len(costs) if costs else 0.0
    worst = max(costs) if costs else 0.0
    calls_per_case = 2.2
    extra = (
        ex_tokens * price.input * CACHE_WRITE_FACTOR
        + len(v3) * calls_per_case * ex_tokens * price.input * CACHE_READ_FACTOR
    ) / 1_000_000
    n = len(v2) + len(v3)
    print("\nCOST ESTIMATE (no API call has been made)")
    print(
        f"  cases needing live calls: {len(v2)} triage-v2 + {len(v3)} triage-v3 = {n} "
        f"(about {n * calls_per_case:.0f} calls at {calls_per_case} per case, "
        "from the last LANL run)"
    )
    print(
        f"  per case from {len(costs)} earlier LANL Haiku cases: mean ${mean:.4f}, max ${worst:.4f}"
    )
    print(
        f"  estimate ${n * mean + extra:.3f} (mean), "
        f"${n * worst + extra:.3f} (every case at the max); "
        f"examples add ~{ex_tokens:,.0f} prompt tokens (${extra:.4f}). "
        f"Hard cap ${settings.feedback.budget_usd:.2f} for the whole loop."
    )
    print(
        "  the triage-v3 count assumes the examples above; the paid run builds them from live "
        "validation verdicts, so the exact text can differ (the count does not)."
    )


def to_json(res: LoopResult) -> dict:
    def conv(o):
        if dataclasses.is_dataclass(o):
            return {k: conv(v) for k, v in dataclasses.asdict(o).items()}
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        return o

    rt = res.retune
    return {
        "sample": conv(res.sample),
        "decisions": [d.model_dump(mode="json") for d in res.decisions],
        "allowlist": [conv(e) for e in rt.allowlist],
        "n_suppressed": len(rt.suppressed),
        "sweep_before": conv(rt.before),
        "sweep_after": conv(rt.after),
        "confidence": conv(rt.confidence),
        "agreement_default": conv(rt.agreement_default),
        "agreement_refit": conv(rt.agreement_refit),
        "examples": [conv(e) for e in rt.examples],
        "examples_text": rt.examples_text,
        "scoring_before": conv(res.scoring_before),
        "scoring_after": conv(res.scoring_after),
        "funnels": [conv(f) for f in res.funnels],
        "sim_seconds": res.sim_seconds,
        "human": conv(res.human),
        "spend": {g.prompt_version: g.spent_usd for g in res.gateways},
    }


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", action="store_true", help="paid run (default: plan only)")
    args = ap.parse_args(argv)
    fb = settings.feedback

    if not settings.paths.database.exists():
        print("No database: run scripts/evaluate_scoring.py --source lanl first.")
        return 1
    attack_path = settings.paths.attack / ATTACK_FILE
    if not attack_path.exists():
        print("No ATT&CK data: run `uv run python scripts/download_attack.py`.")
        return 1
    con = duckdb.connect(str(settings.paths.database), read_only=not args.run)
    if create_events_view(con, [settings.paths.processed_lanl]) == 0:
        print(f"No processed LANL data in {settings.paths.processed_lanl}.")
        return 1
    resolve_users(con)
    create_agent_views(con)
    attack = AttackIndex.load(attack_path)
    price = settings.llm.prices[fb.model]
    run_id = f"loop-{datetime.now(UTC):%Y%m%dT%H%M%S}"

    if args.run:
        llm_cfg = settings.llm.model_copy(update={"backend": "anthropic", "model": fb.model})
        try:
            backend = make_backend(llm_cfg, os.environ)
        except ApiNotAllowed as e:
            print(f"STOPPED: {e}", file=sys.stderr)
            return 3
        ensure_decisions(con)

        def make_llm(version: str, budget: float) -> LLMGateway:
            return LLMGateway(
                backend,
                price,
                budget,
                f"{run_id}-{version}",
                version,
                cache_dir=settings.paths.llm_cache,
                con=con,
            )

        table, write = LOOP_TABLE, True
    else:
        offline = CacheOnlyBackend(fb.model)

        def make_llm(version: str, budget: float) -> LLMGateway:
            return LLMGateway(
                offline, price, 1e9, f"{run_id}-{version}", version, settings.paths.llm_cache
            )

        table, write = None, False

    print(f"== Feedback loop ({'RUN' if args.run else 'PLAN, dry run'}): LANL, {run_id} ==\n")

    t0 = time.monotonic()

    def progress(label, i, n, r):
        status = r.status if args.run or r.status != "error" else "needs live call"
        print(
            f"  [{label} {i}/{n}] {r.incident_id} {status} {r.verdict or '-'} "
            f"({time.monotonic() - t0:.0f}s)",
            flush=True,
        )

    try:
        res = run_loop(
            con,
            settings,
            attack,
            make_llm,
            datetime.now(UTC),
            table=table,
            write_decisions=write,
            progress=progress,
            strict=args.run,
        )
    except LLMAuthError as e:
        print(
            f"\nSTOPPED: the API rejected the request ({e}).\n"
            "Check ANTHROPIC_API_KEY in this terminal (Claude Console -> API keys), then rerun. "
            "No simulated decisions, retune or report were produced; finished calls are cached.",
            file=sys.stderr,
        )
        return 4
    except IncompleteRun as e:
        print(
            f"\nSTOPPED: {e.phase} is incomplete. Cases without a valid verdict:",
            file=sys.stderr,
        )
        for inc, status, err in e.missing:
            print(f"  {inc:<13} {status:<12} {(err or '')[:100]}", file=sys.stderr)
        print(
            "No report was written and the run is not marked complete. Rerun the same command: "
            "cached calls replay for free and only these cases are retried.",
            file=sys.stderr,
        )
        return 5
    print_report(res, settings, plan=not args.run)
    if args.run:
        out = settings.paths.database.parent / "loop" / f"{run_id}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(to_json(res), indent=2, default=str), encoding="utf-8")
        mark_complete(con, run_id, str(out))
        print(f"\nReport saved to {out}; run {run_id} marked complete in loop_runs")
    else:
        estimate(res, historical_case_costs(con, fb.model), settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
