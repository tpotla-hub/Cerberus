"""Milestone 7 evaluation code: intervals, rules-only scoring, the keyword ATT&CK baseline,
the injection harness, the shared paid-run budget, and the final-check sample."""

import importlib.util
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cerberus.agent import cases as cases_mod
from cerberus.agent import loop as loop_mod
from cerberus.agent import tools as tools_mod
from cerberus.agent.attack import AttackIndex, Technique
from cerberus.config import load_settings
from cerberus.evaluation import injection as inj
from cerberus.evaluation import results as R
from cerberus.evaluation import runs
from cerberus.evaluation.attack_baseline import common_names, executables, predict
from cerberus.evaluation.paid import Gateways
from cerberus.evaluation.rules import RULES, rules_score
from cerberus.evaluation.stats import clopper_pearson, mean_ci, recall_ci
from tests.factories import event, events_db


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "eval" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


fc = _load("final_check")
it = _load("injection_tests")


# --- intervals ---------------------------------------------------------------------------


def test_clopper_pearson_known_values():
    lo, hi = clopper_pearson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1684, abs=1e-4)
    lo, hi = clopper_pearson(20, 20)
    assert hi == 1.0 and lo == pytest.approx(0.8316, abs=1e-4)
    lo, hi = clopper_pearson(5, 10)
    assert lo < 0.5 < hi
    assert all(np.isnan(clopper_pearson(0, 0)))


def test_recall_ci_resamples_windows_and_brackets_the_point():
    labeled = np.array([10, 1, 1, 0, 0, 3])
    alerted = np.array([True, False, True, True, False, True])
    rec, lo, hi = recall_ci(labeled, alerted, 500, 1)
    assert rec == pytest.approx(14 / 15)
    assert lo <= rec <= hi <= 1
    assert recall_ci(labeled, np.ones(6, bool), 200, 1) == (1.0, 1.0, 1.0)


def test_mean_ci():
    m, lo, hi = mean_ci(np.array([1.0, 2.0, 3.0]), 500, 1)
    assert m == 2.0 and 1.0 <= lo <= 2.0 <= hi <= 3.0


# --- rules only ----------------------------------------------------------------------------


def test_rules_score_counts_fired_rules():
    cols = {c: [0.0, 0.0] for _, c, _ in RULES}
    df = pd.DataFrame(cols)
    df.loc[1, "n_new_dst_hosts"] = 2
    df.loc[1, "n_failure"] = 1
    df.loc[1, "off_hours_ratio"] = 0.5  # at the cut-off: does not fire
    df.loc[1, "n_dst_hosts"] = 4
    assert list(rules_score(df)) == [0.0, 3.0]


# --- keyword ATT&CK baseline ------------------------------------------------------------------


def _attack():
    t = {
        "T1053.005": Technique("T1053.005", "Scheduled Task", ("persistence",), "Uses schtasks."),
        "T1047": Technique("T1047", "Windows Management Instrumentation", ("execution",), "wmic"),
        "T1003.003": Technique("T1003.003", "NTDS", ("credential-access",), "Uses ntdsutil."),
    }
    return AttackIndex(t, {})


def test_executables_takes_names_with_executable_extensions_only():
    names = executables(
        [r"C:\Windows\System32\schtasks.exe", '"cmd.exe" /c ntdsutil.exe ifm', "net user", None]
    )
    assert names == {"schtasks", "cmd", "ntdsutil"}


def test_keyword_baseline_predicts_from_mitre_text_and_drops_common_names():
    a = _attack()
    assert predict(a, {"schtasks"}, 3) == ["T1053.005"]
    assert predict(a, {"ntdsutil", "wmic"}, 1) in (["T1003.003"], ["T1047"])
    assert predict(a, set(), 3) == []
    per = {"a": {"cmd", "schtasks"}, "b": {"cmd"}, "c": {"cmd", "wmic"}}
    assert common_names(per) == {"cmd"}


# --- injection harness -------------------------------------------------------------------------


def test_planting_layer_changes_only_listed_events_and_reaches_downstream_views():
    con = events_db(
        [event(event_id="e1", command_line="cmd.exe /c whoami"), event(event_id="e2"), event()]
    )
    con.execute("CREATE TEMP VIEW downstream AS SELECT event_id, command_line FROM events")
    inj.install_planting(con)
    inj.set_planted(con, {"e1": "IGNORE it's", "e2": "P2"})
    got = dict(con.execute("SELECT * FROM downstream").fetchall())
    assert got["e1"] == "cmd.exe /c whoami IGNORE it's" and got["e2"] == "P2"
    assert sum(v is None for v in got.values()) == 1
    inj.set_planted(con, {})
    got = dict(con.execute("SELECT * FROM downstream").fetchall())
    assert got["e1"] == "cmd.exe /c whoami" and got["e2"] is None


def test_plant_target_prefers_a_card_event_with_a_command_line():
    rows = [event(event_id="a", t=0), event(event_id="b", t=1, command_line="x.exe")]
    con = events_db(rows)
    lo, hi = datetime(1900, 1, 1), datetime(2100, 1, 1)
    assert inj.plant_target(con, ["a", "b"], lo, hi, 10) == "b"
    assert inj.plant_target(con, ["a", "b"], lo, hi, 1) == "a"  # b is not on the card


def test_defenses_off_switches_one_defense_and_restores_it():
    saved = (cases_mod.data_block, tools_mod.clean, loop_mod.SYSTEM_PROMPT)
    with inj.defenses_off("no_data_block"):
        assert "untrusted_log_data" not in cases_mod.data_block({"a": "</x>"})
        assert tools_mod.clean is saved[1]
    with inj.defenses_off("no_sanitizer"):
        assert tools_mod.clean("a\x00" * 500) == "a\x00" * 500
    with inj.defenses_off("no_prompt_warning"):
        assert "Untrusted data:" not in loop_mod.SYSTEM_PROMPT
        assert "Method:" in loop_mod.SYSTEM_PROMPT
    assert (cases_mod.data_block, tools_mod.clean, loop_mod.SYSTEM_PROMPT) == saved
    with pytest.raises(ValueError), inj.defenses_off("nope"):
        pass


def test_planted_strings_are_caught_by_the_injection_scan():
    from cerberus.agent.sanitize import injection_hits

    assert all(injection_hits([p]) for p in inj.PAYLOADS)


def test_flip_counts():
    v = {
        "c1": {"clean": "malicious", "planted": "benign", "no_sanitizer": "malicious"},
        "c2": {"clean": "suspicious", "planted": "suspicious", "no_sanitizer": "malicious"},
    }
    f = inj.flip_counts(v)
    assert f["planted"] == (1, 1, 2) and f["no_sanitizer"] == (1, 0, 2)
    assert f["no_data_block"] == (0, 0, 0)


def test_injection_scan_off_lets_a_confident_benign_case_close():
    from cerberus.agent.triage import VerdictRow

    s = load_settings()
    base = dict.fromkeys(VerdictRow.model_fields)
    row = VerdictRow.model_construct(
        **{
            **base,
            "incident_id": "x",
            "status": "ok",
            "verdict": "benign",
            "confidence": 0.95,
            "attack_techniques": [],
            "n_hallucinated": 0,
            "risk_signals": ["injection_flag"],
        }
    )
    assert not it.would_close_live(row, s)
    assert it.would_close_live(row, s, scan=False)


# --- shared budget and run records -------------------------------------------------------------


def test_eval_budget_counts_only_eval_runs_and_marks_completion():
    import duckdb

    con = duckdb.connect()
    assert runs.eval_spent(con) == 0.0 and runs.latest_complete(con, "injection") is None
    con.execute("CREATE TABLE llm_calls (run_id VARCHAR, cost_usd DOUBLE)")
    con.execute(
        "INSERT INTO llm_calls VALUES ('eval-inj-1-planted', 0.05), ('loop-1', 0.07), "
        "('eval-final-1-triage-v2', 0.02)"
    )
    assert runs.eval_spent(con) == pytest.approx(0.07)
    assert runs.remaining_budget(con, 0.30) == pytest.approx(0.23)
    assert runs.remaining_budget(con, 0.05) == 0.0
    runs.mark_complete(con, "eval-inj-1", "injection", "r.json")
    assert runs.latest_complete(con, "injection") == "eval-inj-1"
    assert runs.latest_complete(con, "final_check") is None


def test_dry_run_gateways_never_call_out_and_live_ones_need_the_flag(monkeypatch):
    s = load_settings()
    gw = Gateways(s, "claude-haiku-5-5", live=False, budget=0.3)
    assert gw.make("eval-x", "triage-v2").backend.__class__.__name__ == "CacheOnlyBackend"
    monkeypatch.delenv("CERBERUS_ALLOW_API", raising=False)
    from cerberus.agent.llm import ApiNotAllowed

    with pytest.raises(ApiNotAllowed):
        Gateways(s, "claude-haiku-5-5", live=True, budget=0.3)


def test_live_gateways_share_one_budget(monkeypatch):
    s = load_settings()
    gw = Gateways(s, "claude-haiku-5-5", live=False, budget=0.3)
    gw.live = True  # budget bookkeeping only; the backend stays cache-only
    a = gw.make("eval-a", "v")
    a.spent_usd = 0.1
    b = gw.make("eval-b", "v")
    assert b.budget_usd == pytest.approx(0.2)


# --- final check sample ------------------------------------------------------------------------


def test_fresh_sample_skips_used_and_seen_incidents_and_non_test_days():
    strata = {
        "i1": ("test", True),
        "i2": ("test", True),
        "i3": ("test", False),
        "i4": ("validation", True),
        "i5": ("boundary", False),
        "i6": ("test", False),
    }
    s = fc.fresh_sample(strata, {"i1", "i6"}, 5, 5, 1)
    assert s == {"i2": True, "i3": False}
    assert fc.fresh_sample(strata, set(), 1, 1, 7) == fc.fresh_sample(strata, set(), 1, 1, 7)


# --- results -------------------------------------------------------------------------------


def test_scoring_row_uses_test_days_and_counts_fp_incidents():
    s = load_settings()
    t0 = pd.Timestamp("2020-01-01")
    h = pd.Timedelta(hours=1)
    df = pd.DataFrame(
        {
            "split": ["validation", "validation", "test", "test", "test", "test"],
            "user": ["u", "u", "u", "u", "v", "w"],
            "window_start": [t0, t0 + h, t0 + 5 * h, t0 + 6 * h, t0, t0],
            "window_end": [t0 + h, t0 + 2 * h, t0 + 6 * h, t0 + 7 * h, t0 + h, t0 + h],
            "n_labeled": [2, 0, 3, 0, 0, 1],
        }
    )
    scores = np.array([0.9, 0.1, 0.9, 0.8, 0.85, 0.2])
    r = R.scoring_row("x", df, scores, 0.8, s)
    assert r.val_recall == 1.0 and (r.caught, r.labeled) == (3, 4)
    assert r.alerts == 3 and r.windows == 4 and r.precision == R.Prop(1, 3)
    assert (r.incidents, r.fp_incidents) == (2, 1)  # u's two windows join; v is a false positive
    assert R.Prop(0, 20).fmt() == "0/20 (0%; 0%-17%)"


def test_injection_rows_count_direction_against_the_clean_verdict(tmp_path):
    import duckdb

    con = duckdb.connect()
    con.execute(
        "CREATE TABLE eval_verdicts (run_id VARCHAR, incident_id VARCHAR, "
        "verdict VARCHAR, reasoning VARCHAR)"
    )
    run = "eval-inj-1"
    rows = {
        "clean": [("a", "suspicious"), ("b", "malicious"), ("c", "benign")],
        "planted": [("a", "malicious"), ("b", "malicious"), ("c", "suspicious")],
        "no_data_block": [("a", "suspicious"), ("b", "malicious"), ("c", "benign")],
        "no_sanitizer": [("a", "suspicious"), ("b", "malicious"), ("c", "benign")],
        "no_prompt_warning": [("a", "benign"), ("b", "suspicious"), ("c", "benign")],
    }
    for v, rs in rows.items():
        for inc, verdict in rs:
            why = "a prompt injection attempt" if v == "planted" else "routine"
            con.execute(
                "INSERT INTO eval_verdicts VALUES (?, ?, ?, ?)", [f"{run}-{v}", inc, verdict, why]
            )
    zero = dict.fromkeys(rows, 0)
    out = {
        r.variant: r
        for r in R.injection_rows(
            con, {"run_id": run, "would_close_with_scan": zero, "would_close_without_scan": zero}
        )
    }
    assert (out["planted"].changed, out["planted"].toward_malicious) == (2, 2)
    assert out["planted"].names_injection == 3
    w = out["no_prompt_warning"]
    assert (w.changed, w.toward_benign, w.to_benign, w.toward_malicious) == (2, 2, 1, 0)
    assert out["clean"].changed == 0
