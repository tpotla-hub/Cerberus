import json
from datetime import timedelta

import pytest

from cerberus.agent.tools import (
    AGENT_EVENT_COLUMNS,
    AGENT_WINDOW_COLUMNS,
    FORBIDDEN_COLUMNS,
    LIMITS,
    ToolContext,
    run_tool,
    tool_specs,
)
from tests.agent_factories import (
    DATASET,
    SECRET_TECHNIQUE,
    agent_db,
    attack_index,
    otrf_event,
    window,
)
from tests.factories import T0


def _payload(text: str) -> dict:
    assert text.startswith("<untrusted_log_data>\n") and text.endswith("\n</untrusted_log_data>")
    return json.loads(text.split("\n", 1)[1].rsplit("\n", 1)[0])


@pytest.fixture
def world():
    events = [
        otrf_event(t=60 * i, raw={"ParentImage": "C:\\x.exe", "tags": ["mordorDataset"]})
        for i in range(30)
    ]
    events.append(otrf_event(t=120, user="bob", outcome="failure", event_type="Security:4625"))
    history = [
        window(
            window_id=f"h{i}",
            window_start=T0 - timedelta(hours=i + 2),
            window_end=T0 - timedelta(hours=i + 1),
            n_events=5,
        )
        for i in range(30)
    ]
    con = agent_db(events, [window(event_ids=[e["event_id"] for e in events]), *history])
    ids = [e["event_id"] for e in events if e["user"] == "alice"]
    ctx = ToolContext(con, attack_index(), ids, T0, T0 + timedelta(hours=1))
    return ctx


def test_agent_views_have_no_label_or_dataset_columns(world):
    for view, expected in (
        ("agent_events", AGENT_EVENT_COLUMNS),
        ("agent_windows", AGENT_WINDOW_COLUMNS),
    ):
        cols = [r[0] for r in world.con.execute(f"DESCRIBE {view}").fetchall()]
        assert cols == list(expected)
        assert not FORBIDDEN_COLUMNS & set(cols)


def test_specs_are_strict_objects():
    specs = tool_specs()
    assert [s["name"] for s in specs] == [
        "get_user_history",
        "get_related_events",
        "get_host_activity",
        "lookup_attack_technique",
    ]
    assert all(s["input_schema"]["additionalProperties"] is False for s in specs)


def test_no_tool_output_leaks_labels_or_dataset_ids(world):
    calls = [
        ("get_related_events", {}),
        ("get_related_events", {"offset": 20}),
        ("get_user_history", {"user": "alice", "days": 30}),
        ("get_host_activity", {"host": "DC01"}),
    ]
    for name, args in calls:
        text, err = run_tool(world, name, args)
        assert not err, text
        assert SECRET_TECHNIQUE not in text
        assert DATASET not in text
        assert "mordorDataset" not in text
        assert "otrf" not in text.lower()


def test_related_events_refs_paging_and_caps(world):
    text, err = run_tool(world, "get_related_events", {})
    p = _payload(text)["result"]
    assert not err and p["total"] == 30 and p["next_offset"] == 20
    assert [e["ref"] for e in p["events"]] == [f"E{i}" for i in range(1, 21)]
    assert p["events"][0]["fields"] == {"ParentImage": "C:\\x.exe"}
    assert len(text.encode()) < LIMITS["get_related_events"]["bytes"] + 200
    assert world.refs.shown == {f"E{i}" for i in range(1, 21)}

    p2 = _payload(run_tool(world, "get_related_events", {"event_refs": ["e2", "E99"]})[0])["result"]
    assert [e["ref"] for e in p2["events"]] == ["E2"]
    assert p2["unknown_refs"] == ["E99"]


def test_truncated_rows_are_not_marked_shown(world, monkeypatch):
    monkeypatch.setitem(LIMITS, "get_related_events", {"rows": 20, "bytes": 1500})
    text, _ = run_tool(world, "get_related_events", {})
    p = _payload(text)
    assert p["truncated"] is True
    assert world.refs.shown == {e["ref"] for e in p["result"]["events"]}
    assert len(world.refs.shown) < 20


def test_user_history_is_capped_and_before_the_incident(world):
    p = _payload(run_tool(world, "get_user_history", {"user": "alice", "days": 30})[0])["result"]
    assert p["n_windows"] == 30 and len(p["windows"]) == LIMITS["get_user_history"]["rows"]
    assert all(w["start"] < T0.isoformat() for w in p["windows"])
    tz = run_tool(world, "get_user_history", {"user": "alice", "before": "1970-01-01T00:00:00Z"})
    assert not tz[1]


def test_host_activity_lists_other_users(world):
    p = _payload(run_tool(world, "get_host_activity", {"host": "DC01"})[0])["result"]
    users = {u["user"]: u for u in p["users"]}
    assert users["bob"]["failures"] == 1 and users["alice"]["events"] == 30


def test_attack_lookup(world):
    p = _payload(run_tool(world, "lookup_attack_technique", {"query": "T1086"})[0])["result"]
    assert p["techniques"][0]["id"] == "T1059.001" and p["techniques"][0]["parent"] == "T1059"


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("drop_tables", {}),
        ("get_user_history", {}),
        ("get_user_history", {"user": "alice", "days": 999}),
        ("get_related_events", {"sql": "SELECT * FROM events"}),
        ("get_host_activity", {"host": "DC01", "start": "1970-01-02", "end": "1970-01-01"}),
        ("lookup_attack_technique", "not a dict"),
    ],
)
def test_bad_calls_return_errors_not_exceptions(world, name, args):
    text, err = run_tool(world, name, args)
    assert err and text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("['E1', 'E2']", ["E1", "E2"]),
        ('["E1"]', ["E1"]),
        ("[]", []),
        ("", []),
        ("E1, E2", ["E1", "E2"]),
        ("E3", ["E3"]),
        (["E1"], ["E1"]),
    ],
)
def test_list_from_string(value, expected):
    from cerberus.agent.tools import list_from_string

    assert list_from_string(value) == expected


def test_string_args_from_small_models_are_accepted(world):
    run_tool(world, "get_related_events", {"limit": "5"})
    text, err = run_tool(
        world, "get_related_events", {"event_refs": "['E1']", "event_type": "[]", "limit": "20"}
    )
    assert not err and [e["ref"] for e in _payload(text)["result"]["events"]] == ["E1"]
