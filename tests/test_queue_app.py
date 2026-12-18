"""Smoke test of the Streamlit queue page on a tiny synthetic database."""

import re
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from streamlit.testing.v1 import AppTest

from cerberus.config import DEFAULT_CONFIG
from cerberus.schema import conform
from tests.queue_factories import queue_world

APP = Path(__file__).parents[1] / "src" / "cerberus" / "queue" / "app.py"
HIDDEN_WORDS = ("would_auto_close", "would auto-close", "audit", "shadow", "SDWIN", "dataset")


@pytest.fixture
def app(tmp_path, monkeypatch):
    mem, events = queue_world()
    (tmp_path / "otrf").mkdir()
    pq.write_table(conform(pa.Table.from_pylist(events)), tmp_path / "otrf" / "fixture.parquet")
    db = tmp_path / "queue.duckdb"
    mem.execute(f"ATTACH '{db}' AS f")
    for t in ("windows", "alerts", "incidents", "verdicts"):
        mem.execute(f"CREATE TABLE f.{t} AS SELECT * FROM {t}")
    mem.execute("DETACH f")
    cfg = DEFAULT_CONFIG.read_text()
    for key, val in (
        ("database", db),
        ("processed_otrf", tmp_path / "otrf"),
        ("processed_lanl", tmp_path / "lanl"),
        ("attack", tmp_path / "attack"),
    ):
        cfg = re.sub(rf'^{key} = "[^"]*"', f'{key} = "{val}"', cfg, flags=re.M)
    (tmp_path / "config.toml").write_text(cfg)
    monkeypatch.setenv("CERBERUS_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.setenv("CERBERUS_ANALYST", "tester")
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.run()
    assert not at.exception
    return at, db


def _page_text(at: AppTest) -> str:
    parts = [e.value for e in at.markdown] + [e.value for e in at.text]
    parts += [str(e.value) for e in at.metric] + [e.value for e in at.caption]
    parts += [str(o) for r in at.sidebar.radio for o in r.options]
    return "\n".join(map(str, parts))


def test_page_lists_queue_and_hides_policy_flags(app):
    at, _ = app
    radio = at.sidebar.radio[0]
    assert radio.value == "otrf-I00002"  # risk signal first
    assert len(radio.options) == 2
    assert "Routine activity." in _page_text(at)
    assert len(at.dataframe) >= 2  # cited events and other events
    text = _page_text(at).lower()
    assert not [w for w in HIDDEN_WORDS if w.lower() in text]


def test_approve_writes_a_decision_and_leaves_the_queue(app):
    at, db = app
    at.sidebar.radio[0].set_value("otrf-I00001").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Saved approve on otrf-I00001" in s.value for s in at.success)
    with duckdb.connect(str(db)) as con:
        rows = con.execute(
            "SELECT incident_id, action, final_verdict, analyst FROM decisions"
        ).fetchall()
    assert rows == [("otrf-I00001", "approve", "benign", "tester")]
    assert at.sidebar.radio[0].value == "otrf-I00002"
    assert len(at.sidebar.radio[0].options) == 1


def test_override_without_reason_shows_error_and_writes_nothing(app):
    at, db = app
    at.radio(key="action-otrf-I00002").set_value("override")
    at.selectbox(key="verdict-otrf-I00002").set_value("benign")
    at.button[0].click().run()
    assert any("reason code" in e.value for e in at.error)
    assert at.sidebar.radio[0].value == "otrf-I00002"
    with duckdb.connect(str(db)) as con:
        assert con.execute("SELECT count(*) FROM decisions").fetchall() == [(0,)]


def test_override_with_reason_and_escalate_are_logged(app):
    at, db = app
    at.radio(key="action-otrf-I00002").set_value("override")
    at.selectbox(key="verdict-otrf-I00002").set_value("malicious")
    at.selectbox(key="reason-otrf-I00002").set_value("missed_lateral_movement")
    at.text_area(key="note-otrf-I00002").set_value("new host plus failures")
    at.button[0].click().run()
    assert not at.exception and not at.error
    at.radio(key="action-otrf-I00001").set_value("escalate")
    at.button[0].click().run()
    assert not at.exception and not at.error
    with duckdb.connect(str(db)) as con:
        rows = con.execute(
            "SELECT incident_id, action, agent_verdict, final_verdict, reason_code, note "
            "FROM decisions ORDER BY decided_at"
        ).fetchall()
    assert rows == [
        (
            "otrf-I00002",
            "override",
            "suspicious",
            "malicious",
            "missed_lateral_movement",
            "new host plus failures",
        ),
        ("otrf-I00001", "escalate", "benign", None, None, None),
    ]
    assert any("empty" in i.value for i in at.info)


def test_after_a_save_the_queue_moves_to_the_next_incident_not_the_top(app):
    # Regression: the selection reset to the top of the queue after a save, so with
    # "Show decided" on the next Save landed on the same incident again.
    at, db = app
    at.sidebar.toggle[0].set_value(True).run()
    assert at.sidebar.radio[0].value == "otrf-I00002"
    at.button[0].click().run()
    assert at.sidebar.radio[0].value == "otrf-I00001"
    assert [t.value for t in at.toast] == ["Saved approve on otrf-I00002 (suspicious, 0s)."]
    assert at.button[0].label == "Save decision on otrf-I00001"
    at.button[0].click().run()
    with duckdb.connect(str(db)) as con:
        rows = con.execute("SELECT incident_id FROM decisions ORDER BY decided_at").fetchall()
    assert rows == [("otrf-I00002",), ("otrf-I00001",)]


def test_next_incident_order():
    from cerberus.queue.app import next_incident

    assert next_incident(["a", "b", "c"], "a") == "b"
    assert next_incident(["a", "b", "c"], "c") == "b"
    assert next_incident(["a"], "a") is None
