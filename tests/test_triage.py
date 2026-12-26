from datetime import timedelta

from cerberus.agent.cases import Case, load_cases, prepare
from cerberus.agent.triage import triage
from cerberus.config import Price, load_settings
from cerberus.scoring.alerts import build_alerts, write_results
from tests.agent_factories import agent_db, attack_index, otrf_event, window
from tests.factories import T0
from tests.fake_llm import FakeBackend, gateway, submit

SETTINGS = load_settings()


def _world():
    a = [otrf_event(t=60 * i) for i in range(3)]
    b = [otrf_event(t=7200 + i, dataset_id="SDWIN-B", user="bob") for i in range(2)]
    h = timedelta(hours=1)
    wins = [
        window(window_id="wa1", event_ids=[e["event_id"] for e in a], anomaly_score=0.95),
        window(window_id="wa2", window_start=T0 + h, window_end=T0 + 2 * h, anomaly_score=0.3),
        window(
            window_id="wb1",
            dataset_id="SDWIN-B",
            user="bob",
            window_start=T0 + 2 * h,
            window_end=T0 + 3 * h,
            event_ids=[e["event_id"] for e in b],
            anomaly_score=0.5,
            n_new_dst_hosts=1,
            n_failure=2,
        ),
    ]
    con = agent_db(a + b, wins)
    scored = con.execute("SELECT * FROM windows").df()
    alerts, incidents = build_alerts(scored, 0.9, 3600, 1)
    write_results(con, "otrf", {"alerts": alerts, "incidents": incidents})
    return con


def test_load_cases_alerted_then_one_eval_only_per_dataset():
    cases = load_cases(_world(), "otrf")
    assert [(c.case_id, c.kind) for c in cases] == [
        ("otrf-I00001", "alerted"),
        ("otrf-E00001", "eval_only"),
        ("otrf-E00002", "eval_only"),
    ]
    assert cases[0].max_anomaly == 0.95 and len(cases[0].event_ids) == 3
    assert {c.dataset_id for c in cases[1:]} == {"SDWIN-999999999999", "SDWIN-B"}
    assert cases[1].windows[0]["window_id"] == "wa1"  # the dataset's top window


def test_load_cases_filters_alerted_by_incident_id():
    con = _world()
    assert [c.kind for c in load_cases(con, "otrf", [])] == ["eval_only", "eval_only"]
    picked = load_cases(con, "otrf", ["otrf-I00001"])
    assert picked[0].case_id == "otrf-I00001"


def test_risk_signals_from_windows_and_user():
    con = _world()
    bob = next(c for c in load_cases(con, "otrf") if c.user == "bob")
    assert prepare(con, bob, SETTINGS.policy).risk_signals == ["new_host_with_failures"]
    root = Case(
        "x",
        "alerted",
        "otrf",
        None,
        "SYSTEM@NT AUTHORITY",
        T0,
        T0,
        [window(anomaly_score=0.995)],
        [],
    )
    assert prepare(con, root, SETTINGS.policy).risk_signals == [
        "anomaly_above_ceiling",
        "privileged_account",
    ]


def test_triage_writes_verdicts_and_keeps_eval_only_out_of_the_queue():
    con = _world()
    cases = load_cases(con, "otrf")
    rows = triage(
        con,
        cases,
        gateway(FakeBackend([[submit("benign", 0.95)]]), con=con),
        attack_index(),
        SETTINGS,
    )
    assert [r.policy_action for r in rows] == ["queue", "eval_only", "eval_only"]
    assert rows[0].would_auto_close and rows[0].policy_reasons == ["shadow_mode"]
    stored = con.execute(
        "SELECT incident_id, kind, eval_only, policy_action, llm_calls FROM verdicts ORDER BY 1"
    ).fetchall()
    assert stored == [
        ("otrf-E00001", "eval_only", True, "eval_only", 1),
        ("otrf-E00002", "eval_only", True, "eval_only", 1),
        ("otrf-I00001", "alerted", False, "queue", 1),
    ]
    assert con.execute("SELECT count(*) FROM llm_calls").fetchall() == [(3,)]
    cols = {r[0] for r in con.execute("DESCRIBE verdicts").fetchall()}
    assert not {"label", "technique_ids", "n_labeled"} & cols


def test_budget_stop_sends_the_rest_to_the_queue_unsent():
    con = _world()
    cases = load_cases(con, "otrf")
    backend = FakeBackend([[submit()]])
    llm = gateway(backend, price=Price(input=1.0, output=1.0), budget_usd=0.0)
    rows = triage(con, cases[:1] + cases[:1], llm, attack_index(), SETTINGS)
    assert [r.status for r in rows] == ["budget_stop", "budget_stop"]
    assert rows[1].error == "not sent to the LLM" and rows[1].llm_calls == 0
    assert all(r.policy_action == "queue" for r in rows)
    assert backend.requests == []


def test_loop_runs_write_their_own_table_and_examples_reach_the_system_prompt():
    con = _world()
    cases = load_cases(con, "otrf", ["otrf-I00001"])[:1]
    be = FakeBackend([[submit("suspicious", 0.5)]])
    llm = gateway(be, prompt_version="triage-v3")
    rows = triage(con, cases, llm, attack_index(), SETTINGS, examples="EXAMPLES", table="lv")
    assert rows[0].prompt_version == "triage-v3"
    assert con.execute("SELECT count(*) FROM lv").fetchall() == [(1,)]
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert "verdicts" not in tables
    assert be.requests[0].system.endswith("EXAMPLES")
    triage(con, cases, gateway(FakeBackend([[submit()]])), attack_index(), SETTINGS, table=None)
    assert con.execute("SELECT count(*) FROM lv").fetchall() == [(1,)]
