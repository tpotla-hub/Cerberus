"""Run the triage agent on a fixed, seeded sample of incidents and report the results.

  uv run python scripts/evaluate_agent.py --source otrf --n-alerted 2 --n-eval-only 3
  uv run python scripts/evaluate_agent.py --source lanl     # once LANL data is scored
  uv run python scripts/evaluate_agent.py --source lanl --n-redteam 20 --n-other 20 --budget 0.5

Uses the backend in config/default.toml (local Ollama by default). The Claude API is
used only with CERBERUS_LLM_BACKEND=anthropic and CERBERUS_ALLOW_API=1.

Exit status: 0 ok, 1 missing data or tables, 3 backend not allowed.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from datetime import UTC, datetime

import duckdb

from cerberus.agent.attack import ATTACK_FILE, AttackIndex, parent_of
from cerberus.agent.cases import Case, load_cases
from cerberus.agent.llm import ApiNotAllowed, LLMGateway, make_backend, price_for
from cerberus.agent.loop import PROMPT_VERSION
from cerberus.agent.tools import create_agent_views
from cerberus.agent.triage import VerdictRow, triage
from cerberus.config import Settings, load_settings
from cerberus.db import create_events_view
from cerberus.features.users import resolve_users
from cerberus.ingest.otrf import parse_metadata

OTRF_NOTE = """\
NOTE: OTRF agent results are a COVERAGE CHECK, not detection performance.
  * Every OTRF dataset is an attack simulation, so there are no benign incidents to
    measure false positives on, and labels are dataset-level ATT&CK techniques.
  * Eval-only cases are each dataset's top-scoring window, added so technique matching
    covers datasets that raised no alert. They never reach the analyst queue.
  * Lab-name leak: OTRF host and domain names (e.g. MORDORDC, theshire.local) hint that
    the data comes from an attack lab. Host names are kept because they are evidence,
    so a model may lean on them; LANL has no such hint."""


def sample_cases(cases: list[Case], kind: str, n: int | None, seed: int) -> list[Case]:
    pool = [c for c in cases if c.kind == kind]
    if n is None or n >= len(pool):
        return pool
    return sorted(random.Random(f"{seed}:{kind}").sample(pool, n), key=lambda c: c.case_id)


def labeled_incidents(con: duckdb.DuckDBPyConnection, source: str) -> dict[str, bool]:
    """incident_id -> whether any of its alerted windows holds a red-team event (harness only)."""
    rows = con.execute(
        "SELECT a.incident_id, bool_or(w.n_labeled > 0) FROM alerts a "
        "JOIN windows w USING (window_id) WHERE a.source = ? GROUP BY 1 ORDER BY 1",
        [source],
    ).fetchall()
    return {i: bool(lab) for i, lab in rows}


def sample_stratified(labeled: dict[str, bool], n_red: int, n_other: int, seed: int) -> list[str]:
    """Seeded sample of n_red red-team and n_other other incident IDs, sorted."""
    out = []
    for name, flag, n in (("redteam", True, n_red), ("other", False, n_other)):
        pool = sorted(i for i, lab in labeled.items() if lab == flag)
        out += pool if n >= len(pool) else random.Random(f"{seed}:{name}").sample(pool, n)
    return sorted(out)


def expected_techniques(settings: Settings, attack: AttackIndex) -> dict[str, set[str]]:
    out = {}
    for meta_path in sorted(settings.paths.raw_otrf.glob("*/metadata.yaml")):
        meta = parse_metadata(meta_path)
        out[meta.dataset_id] = {attack.canonical(t) or t for t in meta.technique_ids}
    return out


def _pct(n: int, d: int) -> str:
    return f"{n / d:5.0%}" if d else "  n/a"


def match(pred: list[str], expected: set[str]) -> tuple[bool, bool]:
    exact = bool(set(pred) & expected)
    parent = bool({parent_of(t) for t in pred} & {parent_of(t) for t in expected})
    return exact, parent


def summary_rows(rows: list[VerdictRow], expected: dict[str, set[str]] | None) -> None:
    head = (
        f"{'kind':<10}{'n':>4}{'valid':>6}{'inval':>6}{'refus':>6}{'error':>6}{'budgt':>6}"
        f"{'benign':>7}{'susp':>5}{'mal':>5}"
    )
    if expected is not None:
        head += f"{'exact':>7}{'parent':>7}"
    head += (
        f"{'wouldAC':>8}{'closed':>7}{'queued':>7}{'halluc':>7}{'dropT':>6}{'coerc':>6}{'tools':>6}"
    )
    print(head)
    for kind in ("alerted", "eval_only"):
        rs = [r for r in rows if r.kind == kind]
        if not rs:
            continue
        st = {
            s: sum(r.status == s for r in rs)
            for s in ("ok", "invalid", "refused", "error", "budget_stop")
        }
        vd = {v: sum(r.verdict == v for r in rs) for v in ("benign", "suspicious", "malicious")}
        line = (
            f"{kind:<10}{len(rs):>4}{st['ok']:>6}{st['invalid']:>6}{st['refused']:>6}"
            f"{st['error']:>6}{st['budget_stop']:>6}{vd['benign']:>7}{vd['suspicious']:>5}"
            f"{vd['malicious']:>5}"
        )
        if expected is not None:
            ok = [r for r in rs if r.status == "ok"]
            m = [match(r.attack_techniques, expected.get(r.dataset_id or "", set())) for r in ok]
            line += (
                f"{_pct(sum(e for e, _ in m), len(ok)):>7}{_pct(sum(p for _, p in m), len(ok)):>7}"
            )
        line += (
            f"{_pct(sum(r.would_auto_close for r in rs), len(rs)):>8}"
            f"{sum(r.policy_action == 'auto_close' for r in rs):>7}"
            f"{sum(r.policy_action == 'queue' for r in rs):>7}"
            f"{sum(r.n_hallucinated for r in rs):>7}"
            f"{sum(len(r.dropped_techniques) for r in rs):>6}"
            f"{sum(r.coerced or r.via_text for r in rs):>6}"
            f"{sum(r.tool_calls for r in rs) / len(rs):>6.1f}"
        )
        print(line)
    print(
        "  exact/parent: share of valid verdicts with a technique matching the dataset label "
        "(parent = same base technique)\n"
        "  wouldAC: share the policy would auto-close; closed: actually closed "
        "(0 in shadow mode); halluc: cited refs never shown; dropT: unknown technique IDs\n"
        "  coerc: verdicts whose lists came as strings, or that came as JSON text (format fixed "
        "in code; content still validated)"
    )


def case_table(
    rows: list[VerdictRow], expected: dict[str, set[str]] | None, labeled: dict[str, bool] | None
) -> None:
    print(
        f"{'case':<13}{'kind':<10}{'user':<26}{'status':<8}{'verdict':<11}{'conf':>5}  "
        f"{'techniques':<22}{'truth':<22}{'action':<10}reasons"
    )
    for r in rows:
        if expected is not None:
            exp = expected.get(r.dataset_id or "", set())
            exact, parent = match(r.attack_techniques, exp)
            truth = ",".join(sorted(exp)) + (" ✓" if exact else " ~" if parent else "")
        else:
            truth = "red-team" if labeled and labeled.get(r.incident_id) else "-"
        conf = "" if r.confidence is None else f"{r.confidence:.2f}"
        print(
            f"{r.incident_id:<13}{r.kind:<10}{r.user[:25]:<26}{r.status:<8}"
            f"{(r.verdict or '-'):<11}{conf:>5}  {','.join(r.attack_techniques)[:21] or '-':<22}"
            f"{truth[:21]:<22}{r.policy_action:<10}{','.join(r.policy_reasons)}"
        )


def lanl_table(rows: list[VerdictRow], labeled: dict[str, bool]) -> None:
    print(f"{'':<18}{'red-team':>9}{'other':>7}")
    for name, pred in (
        ("malicious/susp.", lambda r: r.verdict in ("malicious", "suspicious")),
        ("benign", lambda r: r.verdict == "benign"),
        ("no valid verdict", lambda r: r.status != "ok"),
        ("would auto-close", lambda r: r.would_auto_close),
    ):
        rt = sum(pred(r) for r in rows if labeled[r.incident_id])
        ot = sum(pred(r) for r in rows if not labeled[r.incident_id])
        print(f"{name:<18}{rt:>9}{ot:>7}")
    missed = [r.incident_id for r in rows if labeled[r.incident_id] and r.would_auto_close]
    print(f"Red-team incidents the policy would auto-close: {len(missed)} {missed or ''}")


def spend(rows: list[VerdictRow], llm: LLMGateway, elapsed: float) -> None:
    n = len(rows)
    hits = sum(c.cache_hit for c in llm.calls)
    tin = sum(r.input_tokens for r in rows)
    tout = sum(r.output_tokens for r in rows)
    cost = sum(r.cost_usd for r in rows)
    print(
        f"LLM calls {len(llm.calls)} ({hits} from cache), tokens in {tin:,} / out {tout:,} "
        f"(per case {tin / max(n, 1):,.0f} / {tout / max(n, 1):,.0f})"
    )
    live = [c for c in llm.calls if not c.cache_hit]
    print(
        f"Prompt cache  read {sum(c.cache_read_tokens for c in live):,} / "
        f"written {sum(c.cache_write_tokens for c in live):,} / "
        f"uncached {sum(c.input_tokens for c in live):,} input tokens (calls sent this run)"
    )
    print(
        f"Cost ${cost:.4f} (budget ${llm.budget_usd:.2f}), "
        f"${cost / max(n, 1) * 1000:.2f} per 1,000 incidents, wall time {elapsed:.0f}s"
    )


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--source", choices=["otrf", "lanl"], required=True)
    ap.add_argument("--n-alerted", type=int, default=None, help="alerted incidents (default all)")
    ap.add_argument("--n-eval-only", type=int, default=None, help="OTRF eval-only cases (all)")
    ap.add_argument("--n-redteam", type=int, default=None, help="LANL: red-team incidents")
    ap.add_argument("--n-other", type=int, default=None, help="LANL: incidents without red team")
    ap.add_argument("--budget", type=float, default=None, help="run cap in USD (config default)")
    ap.add_argument("--seed", type=int, default=settings.eval.seed)
    ap.add_argument("--no-cache", action="store_true", help="don't read or write the LLM cache")
    args = ap.parse_args(argv)
    stratified = args.n_redteam is not None or args.n_other is not None
    if stratified and (args.source != "lanl" or args.n_alerted is not None):
        ap.error("--n-redteam/--n-other are LANL only and replace --n-alerted")

    llm_cfg = settings.llm.with_env(os.environ)
    processed = {"otrf": settings.paths.processed_otrf, "lanl": settings.paths.processed_lanl}
    attack_path = settings.paths.attack / ATTACK_FILE
    if not attack_path.exists():
        print("No ATT&CK data: run `uv run python scripts/download_attack.py`.")
        return 1
    if not settings.paths.database.exists():
        print(f"No database: run `scripts/evaluate_scoring.py --source {args.source}` first.")
        return 1
    con = duckdb.connect(str(settings.paths.database))
    if create_events_view(con, [processed[args.source]]) == 0:
        print(f"No processed {args.source} data in {processed[args.source]}.")
        return 1
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if not {"windows", "alerts", "incidents"} <= tables:
        print(f"No alert tables: run `scripts/evaluate_scoring.py --source {args.source}` first.")
        return 1
    resolve_users(con)
    create_agent_views(con)
    attack = AttackIndex.load(attack_path)

    if stratified:
        labeled_all = labeled_incidents(con, args.source)
        n_rt_all = sum(labeled_all.values())
        ids = sample_stratified(labeled_all, args.n_redteam or 0, args.n_other or 0, args.seed)
        all_cases = load_cases(con, args.source, ids)
    else:
        all_cases = load_cases(con, args.source)
    if not all_cases:
        print(f"No {args.source} incidents: run scripts/evaluate_scoring.py first.")
        return 1
    cases = sample_cases(all_cases, "alerted", None if stratified else args.n_alerted, args.seed)
    if args.source == "otrf":
        cases += sample_cases(all_cases, "eval_only", args.n_eval_only, args.seed)

    try:
        backend = make_backend(llm_cfg, os.environ)
    except ApiNotAllowed as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 3
    run_id = f"{args.source}-{datetime.now(UTC):%Y%m%dT%H%M%S}"
    llm = LLMGateway(
        backend,
        price_for(llm_cfg, backend),
        llm_cfg.run_budget_usd if args.budget is None else args.budget,
        run_id,
        PROMPT_VERSION,
        cache_dir=None if args.no_cache else settings.paths.llm_cache,
        con=con,
        context_tokens=llm_cfg.ollama_context_tokens if backend.name == "ollama" else None,
    )

    title = "OTRF (COVERAGE CHECK)" if args.source == "otrf" else "LANL"
    print(f"== Agent evaluation: {title} ==\n")
    if args.source == "otrf":
        print(OTRF_NOTE + "\n")
    n_all = {k: sum(c.kind == k for c in all_cases) for k in ("alerted", "eval_only")}
    n_run = {k: sum(c.kind == k for c in cases) for k in ("alerted", "eval_only")}
    print(f"Run            {run_id}")
    print(
        f"Backend        {backend.name} / {backend.model}, prompt {PROMPT_VERSION}, "
        f"max {settings.agent.max_tool_calls} tool calls"
    )
    sample = f"Sample (seed {args.seed}) {n_run['alerted']} of {n_all['alerted']} alerted incidents"
    if stratified:
        n_rt = sum(any(w["n_labeled"] > 0 for w in c.windows) for c in cases)
        sample = (
            f"Sample (seed {args.seed}, stratified) {n_rt} of {n_rt_all} red-team + "
            f"{len(cases) - n_rt} of {len(labeled_all) - n_rt_all} other alerted incidents"
        )
    if args.source == "otrf":
        sample += f", {n_run['eval_only']} of {n_all['eval_only']} eval-only cases"
    print(sample)
    p = settings.policy
    print(
        f"Policy         confidence >= {p.confidence_threshold}, risk ceiling {p.risk_ceiling}, "
        f"shadow mode {'ON' if p.shadow_mode else 'off'}, audit {p.audit_rate:.0%}\n"
    )

    t0 = time.monotonic()
    rows = triage(
        con,
        cases,
        llm,
        attack,
        settings,
        progress=lambda i, n, r: print(
            f"  [{i}/{n}] {r.incident_id} {r.status} {r.verdict or '-'} "
            f"({r.tool_calls} tools, {r.llm_calls} calls)",
            flush=True,
        ),
    )
    elapsed = time.monotonic() - t0
    print()

    expected = expected_techniques(settings, attack) if args.source == "otrf" else None
    labeled = {c.case_id: any(w["n_labeled"] > 0 for w in c.windows) for c in cases}
    summary_rows(rows, expected)
    print()
    case_table(rows, expected, labeled)
    if args.source == "lanl":
        print()
        lanl_table(rows, labeled)
    print()
    spend(rows, llm, elapsed)
    errors = sorted({r.error for r in rows if r.error})
    if errors:
        print("Errors: " + " | ".join(e[:120] for e in errors[:5]))
    print(f"\nTables verdicts and llm_calls updated in {settings.paths.database} (run {run_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
