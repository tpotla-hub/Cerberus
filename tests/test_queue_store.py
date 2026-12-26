from datetime import UTC, datetime, timedelta

import duckdb
import pytest
from pydantic import ValidationError

from cerberus.agent.tools import FORBIDDEN_COLUMNS
from cerberus.agent.triage import write_verdicts
from cerberus.policy.autoclose import POLICY_VERSION
from cerberus.queue import store
from tests.queue_factories import queue_world, verdict

OPENED = datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
HIDDEN = FORBIDDEN_COLUMNS - {"event_ids"} | {"would_auto_close", "audit_sample", "policy_reasons"}


@pytest.fixture
def con():
    return queue_world()[0]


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


def _simulated(con, incident_id: str, at: datetime) -> store.AnalystDecision:
    item = store.queue_item(con, incident_id)
    row = store.AnalystDecision(
        decision_id=f"D-sim-{incident_id}-{at:%H%M%S}",
        incident_id=incident_id,
        verdict_id=item["verdict_id"],
        run_id="loop-test",
        source="otrf",
        analyst=store.SIMULATED_ANALYST,
        action="override",
        agent_verdict=item["verdict"],
        agent_confidence=item["confidence"],
        final_verdict="malicious",
        reason_code="missed_lateral_movement",
        would_auto_close=False,
        audit_sample=False,
        opened_at=at.replace(tzinfo=None),
        decided_at=at.replace(tzinfo=None),
        seconds_on_alert=0.0,
        model="fake-model",
        prompt_version="triage-v2",
        policy_version=POLICY_VERSION,
        is_simulated=True,
    )
    store.insert_decision(con, row)
    return row


def test_simulated_rows_never_replace_human_decisions_or_empty_the_queue(con):
    store.record_decision(con, "otrf-I00001", "approve", OPENED, analyst="t", now=OPENED)
    # A later simulated row on the same incident, and one on an undecided incident.
    _simulated(con, "otrf-I00001", OPENED + timedelta(hours=1))
    _simulated(con, "otrf-I00002", OPENED + timedelta(hours=1))
    cur = con.execute("SELECT incident_id, analyst, action FROM current_decisions").fetchall()
    assert cur == [("otrf-I00001", "t", "approve")]
    sim = con.execute("SELECT incident_id FROM simulated_decisions ORDER BY 1").fetchall()
    assert sim == [("otrf-I00001",), ("otrf-I00002",)]
    # otrf-I00002 only has a simulated decision: it stays in the analyst's queue.
    assert [r["incident_id"] for r in store.load_queue(con)] == ["otrf-I00002"]
    item = store.queue_item(con, "otrf-I00001")
    assert item["decided_action"] == "approve"


def test_simulated_flag_and_analyst_name_must_agree(con):
    with pytest.raises(ValueError, match="simulated"):
        store.record_decision(con, "otrf-I00001", "approve", OPENED, analyst="simulated")
    good = _simulated(con, "otrf-I00001", OPENED)
    with pytest.raises(ValidationError, match="is_simulated"):
        store.AnalystDecision(**{**good.model_dump(), "is_simulated": False})
    with pytest.raises(ValidationError, match="is_simulated"):
        store.AnalystDecision(**{**good.model_dump(), "analyst": "t"})


def test_old_decisions_table_gets_is_simulated_in_place():
    c = duckdb.connect()
    old = {k: v for k, v in store.AnalystDecision.model_fields.items() if k != "is_simulated"}
    cols = ", ".join(f'"{k}" VARCHAR' for k in old)
    c.execute(f"CREATE TABLE decisions ({cols})")
    c.execute(
        f"INSERT INTO decisions VALUES ({', '.join('?' * len(old))})",
        ["x"] * len(old),
    )
    store.ensure_decisions(c)
    assert store.table_columns(c, "decisions") == list(store.AnalystDecision.model_fields)
    assert c.execute("SELECT decision_id, is_simulated FROM decisions").fetchall() == [("x", False)]
    assert c.execute("SELECT count(*) FROM current_decisions").fetchall() == [(1,)]
    tables = {r[0] for r in c.execute("SHOW TABLES").fetchall()}
    assert not any(t.startswith("decisions_old") for t in tables)
