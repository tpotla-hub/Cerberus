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
