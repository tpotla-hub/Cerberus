"""Run cases through the agent and the policy, and write the ``verdicts`` table."""

from __future__ import annotations

from datetime import UTC, datetime

import duckdb
from pydantic import BaseModel, ConfigDict

from cerberus.agent.attack import AttackIndex
from cerberus.agent.cases import Case, build_card, prepare
from cerberus.agent.llm import LLMGateway
from cerberus.agent.loop import AgentResult, run_agent
from cerberus.agent.tools import ToolContext
from cerberus.config import Settings
from cerberus.db import ensure_table
from cerberus.policy.autoclose import Decision, PolicyInput, decide
from cerberus.schema import insert_sql


class VerdictRow(BaseModel):
    """One row of the ``verdicts`` table: the agent's suggestion and the policy's decision."""

    model_config = ConfigDict(extra="forbid")

    verdict_id: str
    run_id: str
    incident_id: str
    kind: str  # alerted | eval_only
    eval_only: bool
    source: str
    dataset_id: str | None
    user: str
    status: str
    verdict: str | None
    confidence: float | None
    attack_techniques: list[str]
    dropped_techniques: list[str]
    reasoning: str | None
    cited_event_ids: list[str]
    hallucinated_refs: list[str]
    n_hallucinated: int
    tool_calls: int
    turns: int
    retries: int
    via_text: bool
    coerced: bool
    error: str | None
    injection_hits: list[str]
    risk_signals: list[str]
    would_auto_close: bool
    audit_sample: bool
    policy_action: str
    policy_reasons: list[str]
    backend: str
    model: str
    prompt_version: str
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    created_at: datetime


def verdict_row(
    case: Case, res: AgentResult, dec: Decision, llm: LLMGateway, first_call: int
) -> VerdictRow:
    calls = [c for c in llm.calls[first_call:] if c.incident_id == case.case_id]
    v = res.verdict
    return VerdictRow(
        verdict_id=f"{llm.run_id}:{case.case_id}",
        run_id=llm.run_id,
        incident_id=case.case_id,
        kind=case.kind,
        eval_only=case.eval_only,
        source=case.source,
        dataset_id=case.dataset_id,
        user=case.user,
        status=res.status,
        verdict=v.verdict if v else None,
        confidence=v.confidence if v else None,
        attack_techniques=res.techniques,
        dropped_techniques=res.dropped_techniques,
        reasoning=v.reasoning if v else None,
        cited_event_ids=res.cited_event_ids,
        hallucinated_refs=res.hallucinated_refs,
        n_hallucinated=len(res.hallucinated_refs),
        tool_calls=res.tool_calls,
        turns=res.turns,
        retries=res.retries,
        via_text=res.via_text,
        coerced=res.coerced,
        error=res.error,
        injection_hits=case.injection,
        risk_signals=case.risk_signals,
        would_auto_close=dec.would_auto_close,
        audit_sample=dec.audit_sample,
        policy_action=dec.action,
        policy_reasons=list(dec.reasons),
        backend=llm.backend.name,
        model=llm.backend.model,
        prompt_version=llm.prompt_version,
        llm_calls=len(calls),
        input_tokens=sum(
            c.input_tokens + c.cache_read_tokens + c.cache_write_tokens for c in calls
        ),
        output_tokens=sum(c.output_tokens for c in calls),
        cost_usd=sum(c.cost_usd for c in calls),
        created_at=datetime.now(UTC).replace(tzinfo=None),
    )


def triage_case(
    con: duckdb.DuckDBPyConnection,
    case: Case,
    llm: LLMGateway,
    attack: AttackIndex,
    settings: Settings,
    skip_reason: str | None = None,
    examples: str | None = None,
) -> VerdictRow:
    """Prepare, run the agent (unless ``skip_reason``), apply the policy."""
    prepare(con, case, settings.policy)
    first_call = len(llm.calls)
    if skip_reason:
        res = AgentResult(status=skip_reason, error="not sent to the LLM")
    else:
        ctx = ToolContext(con, attack, case.event_ids, case.start, case.end)
        card = build_card(case, ctx, settings.agent.card_events)
        res = run_agent(
            card,
            ctx,
            llm,
            case.case_id,
            settings.agent.max_tool_calls,
            settings.llm.max_tokens,
            examples,
        )
    dec = decide(
        PolicyInput(
            incident_id=case.case_id,
            status=res.status,
            verdict=res.verdict.verdict if res.verdict else None,
            confidence=res.verdict.confidence if res.verdict else None,
            techniques=tuple(res.techniques),
            n_hallucinated=len(res.hallucinated_refs),
            risk_signals=tuple(case.risk_signals),
            eval_only=case.eval_only,
        ),
        settings.policy,
    )
    return verdict_row(case, res, dec, llm, first_call)


def triage(
    con: duckdb.DuckDBPyConnection,
    cases: list[Case],
    llm: LLMGateway,
    attack: AttackIndex,
    settings: Settings,
    progress=None,
    examples: str | None = None,
    table: str | None = "verdicts",
) -> list[VerdictRow]:
    """Triage every case; after a budget stop, the rest go to the queue unsent.

    Rows go to ``table``: ``verdicts`` feeds the analyst queue; the feedback loop writes
    ``loop_verdicts`` so its runs never reach the queue; None writes nothing (dry runs).
    """
    rows: list[VerdictRow] = []
    stopped = False
    for i, case in enumerate(cases, 1):
        skip = "budget_stop" if stopped else None
        row = triage_case(con, case, llm, attack, settings, skip, examples)
        stopped = stopped or row.status == "budget_stop"
        rows.append(row)
        if table:
            write_verdicts(con, [row], table)
        if progress:
            progress(i, len(cases), row)
    return rows


def write_verdicts(
    con: duckdb.DuckDBPyConnection, rows: list[VerdictRow], table: str = "verdicts"
) -> None:
    ensure_table(con, VerdictRow, table, "verdict_id")
    sql = insert_sql(VerdictRow, table, replace=True)
    for r in rows:
        con.execute(sql, [getattr(r, c) for c in VerdictRow.model_fields])
