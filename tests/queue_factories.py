"""A small queue world: two alerted OTRF incidents with queued agent verdicts."""

from __future__ import annotations

from datetime import datetime, timedelta

import duckdb

from cerberus.agent.triage import VerdictRow, write_verdicts
from cerberus.scoring.alerts import build_alerts, write_results
from tests.agent_factories import agent_db, otrf_event, window
from tests.factories import T0


def verdict(incident_id: str, run_id: str = "otrf-20261218T000000", **kw) -> VerdictRow:
    row = dict(
        verdict_id=f"{run_id}:{incident_id}",
        run_id=run_id,
        incident_id=incident_id,
        kind="alerted",
        eval_only=False,
        source="otrf",
        dataset_id="SDWIN-999999999999",
        user="alice",
        status="ok",
        verdict="benign",
        confidence=0.6,
        attack_techniques=[],
        dropped_techniques=[],
        reasoning="Routine activity.",
        cited_event_ids=[],
        hallucinated_refs=[],
        n_hallucinated=0,
        tool_calls=1,
        turns=2,
        retries=0,
        via_text=False,
        coerced=False,
        error=None,
        injection_hits=[],
        risk_signals=[],
        would_auto_close=False,
        audit_sample=False,
        policy_action="queue",
        policy_reasons=["low_confidence"],
        backend="fake",
        model="fake-model",
        prompt_version="triage-v2",
        llm_calls=2,
        input_tokens=10,
        output_tokens=5,
        cost_usd=0.0,
        created_at=datetime.strptime(run_id.split("-")[1], "%Y%m%dT%H%M%S"),
    )
    row.update(kw)
    return VerdictRow(**row)


def queue_world() -> tuple[duckdb.DuckDBPyConnection, list[dict]]:
    """(connection, events): incidents otrf-I00001 (alice) and otrf-I00002 (bob, risky)."""
    a = [otrf_event(t=60 * i) for i in range(3)]
    b = [otrf_event(t=7200 + i, user="bob") for i in range(2)]
    h = timedelta(hours=1)
    wins = [
        window(window_id="wa", event_ids=[e["event_id"] for e in a], anomaly_score=0.95),
        window(
            window_id="wb",
            user="bob",
            window_start=T0 + 2 * h,
            window_end=T0 + 3 * h,
            event_ids=[e["event_id"] for e in b],
            anomaly_score=0.5,
        ),
    ]
    c = agent_db(a + b, wins)
    alerts, incidents = build_alerts(c.execute("SELECT * FROM windows").df(), 0.4, 3600, 1)
    write_results(c, "otrf", {"alerts": alerts, "incidents": incidents})
    users = dict(c.execute("SELECT incident_id, user FROM incidents").fetchall())
    assert users == {"otrf-I00001": "alice", "otrf-I00002": "bob"}
    write_verdicts(
        c,
        [
            verdict("otrf-I00001", cited_event_ids=[a[1]["event_id"]]),
            verdict("otrf-I00002", user="bob", verdict="suspicious", risk_signals=["x"]),
        ],
    )
    return c, a + b
