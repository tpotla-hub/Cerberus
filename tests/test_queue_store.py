from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from cerberus.agent.tools import FORBIDDEN_COLUMNS
from cerberus.agent.triage import VerdictRow, write_verdicts
from cerberus.policy.autoclose import POLICY_VERSION
from cerberus.queue import store
from cerberus.scoring.alerts import build_alerts, write_results
from tests.agent_factories import agent_db, otrf_event, window
from tests.factories import T0

OPENED = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
HIDDEN = FORBIDDEN_COLUMNS - {"event_ids"} | {"would_auto_close", "audit_sample", "policy_reasons"}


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


@pytest.fixture
def con():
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
    return c


def test_queue_sorted_by_risk_then_anomaly_and_label_free(con):
    q = store.load_queue(con)
    assert [r["incident_id"] for r in q] == ["otrf-I00002", "otrf-I00001"]
    assert set(q[0]) == set(store.QUEUE_COLUMNS)
    assert not set(q[0]) & HIDDEN


def test_queue_uses_latest_verdict_and_skips_eval_only_and_auto_closed(con):
    write_verdicts(
        con,
        [
            verdict("otrf-I00001", run_id="otrf-20261219T000000", verdict="malicious"),
            verdict("otrf-I00002", run_id="otrf-20261219T000000", policy_action="auto_close"),
            verdict("otrf-E00001", kind="eval_only", eval_only=True, policy_action="eval_only"),
        ],
    )
    q = store.load_queue(con)
    assert [(r["incident_id"], r["verdict"]) for r in q] == [("otrf-I00001", "malicious")]


def test_events_split_cited_and_other_without_labels(con):
    item = store.queue_item(con, "otrf-I00001")
    cited, other, total = store.load_events(con, item)
    assert total == 3 and len(cited) == 1 and len(other) == 2
    assert cited[0]["event_id"] == item["cited_event_ids"][0]
    assert not set(cited[0]) & HIDDEN
    _, capped, _ = store.load_events(con, item, limit=1)
    assert len(capped) == 1
    feats = store.top_window_features(con, "otrf-I00001")
    assert feats["anomaly_score"] == 0.95 and not set(feats) & (HIDDEN | {"split"})


def test_approve_appends_row_and_hides_incident(con):
    d = store.record_decision(
        con, "otrf-I00001", "approve", OPENED, analyst="t", now=OPENED + timedelta(seconds=42)
    )
    assert d.final_verdict == "benign" and d.seconds_on_alert == 42.0
    assert d.policy_version == POLICY_VERSION and d.verdict_id.endswith("otrf-I00001")
    row = con.execute(
        "SELECT action, final_verdict, analyst, would_auto_close, decided_at FROM decisions"
    ).fetchall()
    assert row == [("approve", "benign", "t", False, datetime(2026, 12, 18, 12, 0, 42))]
    assert [r["incident_id"] for r in store.load_queue(con)] == ["otrf-I00002"]
    assert len(store.load_queue(con, include_decided=True)) == 2


def test_override_needs_reason_code_and_a_different_verdict(con):
    with pytest.raises(ValidationError, match="reason code"):
        store.record_decision(con, "otrf-I00001", "override", OPENED, final_verdict="malicious")
    with pytest.raises(ValidationError, match="different"):
        store.record_decision(con, "otrf-I00001", "override", OPENED, "benign", "known_admin_task")
    with pytest.raises(ValidationError, match="reason_code"):
        store.record_decision(con, "otrf-I00001", "override", OPENED, "malicious", "made_up")
    d = store.record_decision(
        con, "otrf-I00001", "override", OPENED, "malicious", "missed_lateral_movement", "  "
    )
    assert (d.agent_verdict, d.final_verdict, d.note) == ("benign", "malicious", None)
    assert con.execute("SELECT count(*) FROM decisions").fetchall() == [(1,)]


def test_escalate_has_no_final_verdict(con):
    d = store.record_decision(con, "otrf-I00002", "escalate", OPENED, note="check with IR")
    assert d.final_verdict is None and d.reason_code is None and d.note == "check with IR"
    with pytest.raises(ValidationError, match="escalate"):
        store.record_decision(con, "otrf-I00002", "escalate", OPENED, final_verdict="benign")


def test_unknown_action_and_unqueued_incident_are_rejected(con):
    with pytest.raises(ValidationError, match="action"):
        store.record_decision(con, "otrf-I00001", "close", OPENED)
    with pytest.raises(ValueError, match="not in the queue"):
        store.record_decision(con, "otrf-I09999", "approve", OPENED)


def test_approve_without_agent_verdict_is_rejected(con):
    write_verdicts(con, [verdict("otrf-I00001", status="invalid", verdict=None, confidence=None)])
    with pytest.raises(ValidationError, match="nothing to approve"):
        store.record_decision(con, "otrf-I00001", "approve", OPENED)


def test_decisions_are_append_only_and_current_is_latest(con):
    store.record_decision(con, "otrf-I00001", "approve", OPENED, now=OPENED)
    store.record_decision(
        con,
        "otrf-I00001",
        "override",
        OPENED,
        "suspicious",
        "insufficient_evidence",
        now=OPENED + timedelta(minutes=1),
    )
    assert con.execute("SELECT count(*) FROM decisions").fetchall() == [(2,)]
    cur = con.execute("SELECT action, final_verdict FROM current_decisions").fetchall()
    assert cur == [("override", "suspicious")]


def test_note_length_capped(con):
    with pytest.raises(ValidationError):
        store.record_decision(con, "otrf-I00002", "escalate", OPENED, note="x" * 2001)


def test_decision_model_has_no_label_column():
    assert not set(store.AnalystDecision.model_fields) & {"label", "technique_ids", "n_labeled"}


def test_default_analyst_prefers_env():
    assert store.default_analyst({"CERBERUS_ANALYST": "tp"}) == "tp"
    assert store.default_analyst({})
