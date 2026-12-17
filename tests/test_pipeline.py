import numpy as np
import pytest

from cerberus.config import load_settings
from cerberus.scoring import pipeline
from cerberus.scoring.pipeline import SplitImbalanceError, run_scoring
from tests.factories import event, events_db

DAY, H = 86_400, 3600
USERS = [f"U{i}@DOM1" for i in range(8)]


def _settings(baseline_days=4, validation_end_day=None):
    # The real config pins LANL's validation end day; the synthetic slice defaults to 50/50.
    s = load_settings()
    return s.model_copy(
        update={
            "lanl": s.lanl.model_copy(update={"baseline_days": baseline_days}),
            "iforest": s.iforest.model_copy(update={"n_estimators": 50}),
            "scoring": s.scoring.model_copy(update={"validation_end_day": validation_end_day}),
        }
    )


def _normal_day(rng, day):
    rows = []
    for u, user in enumerate(USERS):
        for hour in (9, 11, 14):
            for k in range(int(rng.integers(3, 7))):
                rows.append(
                    event(t=day * DAY + hour * H + k * 60, user=user, src_host=f"C{u}",
                          dst_host=f"S{k % 2}", outcome="success")
                )  # fmt: skip
    return rows


def _attack(day, user="U1@DOM1", hosts=25):
    """Burst of failed network logons to many new hosts at 02:00, labeled red team."""
    return [
        event(t=day * DAY + 2 * H + k * 30, user=user, src_host="C1", dst_host=f"X{day}-{k}",
              outcome="failure" if k % 2 else "success", label=True)
        for k in range(hosts)
    ]  # fmt: skip


def _lanl_slice(attack_days):
    rng = np.random.default_rng(3)
    rows = [r for d in range(10) for r in _normal_day(rng, d)]
    for d in attack_days:
        rows += _attack(d)
    return rows


def test_lanl_pipeline_tunes_on_validation_and_reports_test():
    rows = _lanl_slice(attack_days=[2, 5, 8])  # baseline, validation, test
    con = events_db(rows)
    run = run_scoring(con, "lanl", _settings())

    assert run.split_labeled == {"baseline": 25, "validation": 25, "test": 25}
    # the baseline-day attack window is left out of the fit
    base = run.windows[run.windows["split"] == "baseline"]
    assert run.n_fit == len(base) - 1
    assert run.fit_excluded == (1, 25)  # (windows, red-team events) kept out of the fit
    val, test = run.variants["combined | all"]
    assert val.recall >= 0.95
    assert test.recall == 1.0 and test.alerts >= 1
    assert set(run.variants) == {
        f"{v} | {fs}"
        for v in ("baseline only", "iforest only", "combined")
        for fs in ("all", "no_shares")
    }
    assert set(run.weights) == {"all", "no_shares"}
    assert run.weight in _settings().scoring.weight_grid
    attack_windows = set(run.windows.loc[run.windows["n_labeled"] > 0, "window_id"])
    assert attack_windows - set(base["window_id"]) <= set(run.alerts["window_id"])
    assert (run.alerts["split"] != "baseline").all()
    per_user = run.windows["baseline_source"].eq("user")
    assert per_user.all()  # every user has >= min_windows baseline windows here

    stored = con.execute("SELECT count(*) FROM alerts WHERE source = 'lanl'").fetchall()[0][0]
    assert stored == len(run.alerts)
    cols = {r[0] for r in con.execute("DESCRIBE alerts").fetchall()}
    assert not cols & {"label", "n_labeled", "technique_ids"}


def test_lanl_validation_end_day_from_config_sets_the_split():
    rows = _lanl_slice(attack_days=[2, 4, 5, 8])  # baseline days 0..3, post days 4..9
    default = run_scoring(events_db(rows), "lanl", _settings(), write=False)
    assert default.split_labeled == {"baseline": 25, "validation": 50, "test": 25}  # 4..6 | 7..9

    run = run_scoring(events_db(rows), "lanl", _settings(validation_end_day=4), write=False)
    assert (run.periods.baseline_end_day, run.periods.validation_end_day) == (4, 5)
    assert run.split_labeled == {"baseline": 25, "validation": 25, "test": 50}  # 4 | 5..9
    days = run.windows["window_start"].dt.floor("D").dt.day - 1  # epoch day 0 = Jan 1
    assert set(days[run.windows["split"] == "validation"]) == {4}
    assert set(days[run.windows["split"] == "test"]) == {5, 6, 7, 8, 9}


def test_lanl_new_user_falls_back_to_global_baseline():
    rows = _lanl_slice(attack_days=[5, 8])
    rows.append(event(t=7 * DAY + 10 * H, user="NEW@DOM1", src_host="C99", dst_host="S0"))
    run = run_scoring(events_db(rows), "lanl", _settings(), write=False)
    new = run.windows[run.windows["user"] == "NEW@DOM1"]
    assert list(new["baseline_source"]) == ["global"]


def test_lanl_lopsided_split_stops_before_tuning(monkeypatch):
    def must_not_run(*a, **k):
        raise AssertionError("fitting started despite the lopsided split")

    monkeypatch.setattr(pipeline, "fit_iforest", must_not_run)
    monkeypatch.setattr(pipeline, "fit_baselines", must_not_run)
    rows = _lanl_slice(attack_days=[5, 6])  # validation only: test holds 0%
    con = events_db(rows)
    with pytest.raises(SplitImbalanceError) as err:
        run_scoring(con, "lanl", _settings())
    assert err.value.counts == {"baseline": 0, "validation": 50, "test": 0}
    assert "Stopping before tuning" in str(err.value)
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    assert "alerts" not in tables


def test_otrf_pipeline_is_global_and_alerts_on_top_share():
    rows = []
    for d in range(10):
        ds = f"SDWIN-{d:02d}"
        n = 200 if d == 3 else 5  # one dataset is far busier
        rows += [
            event(t=d * DAY + k, source="otrf", dataset_id=ds, user=f"u{j}@D",
                  dst_host="WKS5", technique_ids=["T1003.001"], label=None)
            for j in range(3) for k in range(n)
        ]  # fmt: skip
    con = events_db(rows)
    run = run_scoring(con, "otrf", _settings())
    assert len(run.windows) == 30 and run.n_fit == 30
    assert (run.windows["baseline_source"] == "global").all()
    assert (run.windows["split"] == "all").all()
    assert run.weight == 0.5
    assert len(run.alerts) == 3  # top 10% of 30 windows
    assert run.coverage["combined | all"] == {"SDWIN-03"}
    assert len(run.coverage) == 6
    assert set(run.alerts["dataset_id"]) == {"SDWIN-03"}


def test_lanl_report_runs_on_the_synthetic_slice(capsys):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "evaluate_scoring", Path(__file__).parents[1] / "scripts" / "evaluate_scoring.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    settings = _settings()
    run = run_scoring(events_db(_lanl_slice([2, 5, 8])), "lanl", settings, write=False)
    mod.report_lanl(run, settings)
    out = capsys.readouterr().out
    assert "combined | no_shares" in out and "val prec" in out
    assert "Red-team events per split" in out
    assert "left out 1 baseline windows holding 25 of 25 baseline-day red-team events (all" in out
    assert "post-baseline days split 50/50" in out
    lines = out.splitlines()
    day_rows = lines[lines.index("Alerts per day (alerts from the combined score's validation "
                                 "threshold)") + 2:][:6]  # fmt: skip
    assert [r.split()[:2] for r in day_rows] == [
        ["4", "validation"], ["5", "validation"], ["6", "validation"],
        ["7", "test"], ["8", "test"], ["9", "test"],
    ]  # fmt: skip
    caught = {int(r.split()[0]): int(r.split()[5]) for r in day_rows}
    assert caught[5] == 25 and caught[8] == 25  # both attack days fully caught


def test_dataset_best_ranks():
    import pandas as pd

    from cerberus.scoring.pipeline import dataset_best_ranks

    w = pd.DataFrame(
        {
            "dataset_id": ["A", "A", "B", "C", "C"],
            "anomaly_score": [0.2, 0.9, 0.5, 0.5, 0.1],
        },
        index=[10, 11, 12, 13, 14],  # non-default index on purpose
    )
    got = dataset_best_ranks(w)
    assert got["A"] == (1, 5, 1.0)
    assert got["B"] == (2, 5, 0.8)  # tie with C: both rank 2, 4 of 5 at or below
    assert got["C"] == (2, 5, 0.8)
