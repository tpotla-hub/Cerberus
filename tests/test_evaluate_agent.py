import importlib.util
from datetime import datetime
from pathlib import Path

from cerberus.agent.cases import Case

_spec = importlib.util.spec_from_file_location(
    "evaluate_agent", Path(__file__).parents[1] / "scripts" / "evaluate_agent.py"
)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def test_technique_match_exact_and_parent():
    assert ev.match(["T1003.001"], {"T1003.001"}) == (True, True)
    assert ev.match(["T1003.002"], {"T1003.001"}) == (False, True)
    assert ev.match(["T1003"], {"T1003.001"}) == (False, True)
    assert ev.match(["T1059.001"], {"T1003.001"}) == (False, False)
    assert ev.match([], {"T1003.001"}) == (False, False)


def test_sample_is_seeded_and_per_kind():
    t = datetime(2020, 1, 1)
    cases = [
        Case(f"c{i}", "alerted" if i % 2 else "eval_only", "otrf", None, "u", t, t, [], [])
        for i in range(20)
    ]
    a = ev.sample_cases(cases, "alerted", 3, 7)
    assert a == ev.sample_cases(cases, "alerted", 3, 7)
    assert len(a) == 3 and all(c.kind == "alerted" for c in a)
    assert len(ev.sample_cases(cases, "eval_only", None, 7)) == 10


def test_stratified_sample_is_seeded_and_balanced():
    labeled = {f"lanl-I{i:05d}": i % 5 == 0 for i in range(100)}
    ids = ev.sample_stratified(labeled, 4, 6, 7)
    assert ids == ev.sample_stratified(labeled, 4, 6, 7)
    assert ids == sorted(ids) and len(set(ids)) == 10
    assert sum(labeled[i] for i in ids) == 4
    assert ids != ev.sample_stratified(labeled, 4, 6, 8)
    # asking for more than the pool returns the whole pool
    assert len(ev.sample_stratified(labeled, 50, 0, 7)) == 20


def test_labeled_incidents_flags_any_red_team_window():
    import duckdb

    con = duckdb.connect()
    con.execute("CREATE TABLE alerts (incident_id VARCHAR, window_id VARCHAR, source VARCHAR)")
    con.execute("CREATE TABLE windows (window_id VARCHAR, n_labeled BIGINT)")
    con.execute(
        "INSERT INTO alerts VALUES ('I1','w1','lanl'),('I1','w2','lanl'),('I2','w3','lanl'),"
        "('I3','w4','otrf')"
    )
    con.execute("INSERT INTO windows VALUES ('w1',0),('w2',3),('w3',0),('w4',1)")
    assert ev.labeled_incidents(con, "lanl") == {"I1": True, "I2": False}
