from datetime import datetime, timedelta

import pytest

from cerberus.config import FeatureConfig
from cerberus.features.windows import (
    FEATURES,
    FIT_ALL,
    Periods,
    Window,
    build_windows,
    periods_for,
)
from tests.factories import T0, event, events_db

H = 3600
DAY = 86_400
CFG = FeatureConfig(
    window_seconds=H,
    off_hours_start=19,
    off_hours_end=7,
    rare_process_max_users=1,
    rare_event_type_share=0.2,
    drop_machine_accounts=True,
)
ALL = Periods(fit_end=FIT_ALL)


def _windows(rows, cfg=CFG, periods=ALL, source="lanl"):
    con = events_db(rows)
    return build_windows(con, source, cfg, periods)


def _one(df, user="U1@DOM1", start=0):
    """The single window of ``user`` starting ``start`` seconds after epoch 0."""
    sel = df[(df["user"] == user) & (df["window_start"] == T0 + timedelta(seconds=start))]
    assert len(sel) == 1, sel
    return sel.iloc[0]


def test_counts_hosts_outcomes_and_event_ids():
    rows = [
        event(t=10, dst_host="C2", src_host="C1", outcome="success", event_type="LogOn"),
        event(t=20, dst_host="C3", src_host="C1", outcome="failure", event_type="LogOn"),
        event(t=30, dst_host="C3", src_host="C9", outcome="failure", event_type="TGS"),
        event(t=40, dst_host=None, src_host="C1", outcome=None, event_type="LogOff"),
    ]
    w = _one(_windows(rows))
    assert (w.n_events, w.n_dst_hosts, w.n_src_hosts, w.n_event_types) == (4, 2, 2, 3)
    assert (w.n_success, w.n_failure) == (1, 2)
    assert w.failure_ratio == pytest.approx(2 / 3)  # events with no outcome don't count
    assert list(w.event_ids) == [r["event_id"] for r in rows]


def test_no_outcomes_gives_zero_failure_ratio():
    w = _one(_windows([event(t=1, outcome=None)]))
    assert w.failure_ratio == 0.0


def test_logon_types_from_both_sources_map_to_one_set():
    rows = [
        event(t=1, logon_type="Network"),
        event(t=2, logon_type="3"),
        event(t=3, logon_type="Interactive"),
        event(t=4, logon_type="2"),
        event(t=5, logon_type="10"),
        event(t=6, logon_type="Service"),
        event(t=7, logon_type="Batch"),
        event(t=8, logon_type="NewCredentials"),
        event(t=9, logon_type=None),
    ]
    w = _one(_windows(rows))
    assert w.n_logon_network == 2
    assert w.n_logon_interactive == 2
    assert w.n_logon_remote_interactive == 1
    assert w.n_logon_service_batch == 2
    assert w.n_logon_other == 1  # NewCredentials; the null logon type is not counted


def test_off_hours_ratio_wraps_midnight():
    df = _windows([event(t=2 * H + 5), event(t=2 * H + 6), event(t=12 * H + 1), event(t=20 * H)])
    assert _one(df, start=2 * H).off_hours_ratio == 1.0  # 02:00
    assert _one(df, start=12 * H).off_hours_ratio == 0.0  # 12:00
    assert _one(df, start=20 * H).off_hours_ratio == 1.0  # 20:00


def test_first_time_user_host_pairs_counted_once():
    rows = [
        event(t=10, src_host="C1", dst_host="C2"),
        event(t=20, src_host="C1", dst_host="C2"),
        event(t=30, src_host="C1", dst_host="C5"),
        event(t=H + 10, src_host="C1", dst_host="C2"),  # seen before
        event(t=H + 20, src_host="C7", dst_host="C6"),  # both new
        event(t=H + 30, user="U2@DOM1", src_host="C1", dst_host="C2"),  # new for U2
    ]
    df = _windows(rows)
    first, second = _one(df, start=0), _one(df, start=H)
    assert (first.n_new_dst_hosts, first.n_new_src_hosts) == (2, 1)
    assert (second.n_new_dst_hosts, second.n_new_src_hosts) == (1, 1)
    u2 = _one(df, user="U2@DOM1", start=H)
    assert (u2.n_new_dst_hosts, u2.n_new_src_hosts) == (1, 1)


def test_rare_processes_and_event_types_use_the_fit_set():
    # fit set = day 0 (baseline end at day 1). cmd.exe is used by two users -> common;
    # evil.exe by one -> rare; new.exe never appears in the fit set -> rare.
    fit_end = datetime(1970, 1, 2)
    periods = Periods(fit_end=fit_end, baseline_end_day=1, validation_end_day=2)
    rows = [
        event(t=10, user="A@D", process="cmd.exe", event_type="LogOn"),
        event(t=11, user="B@D", process="cmd.exe", event_type="LogOn"),
        event(t=12, user="A@D", process="evil.exe", event_type="LogOn"),
        event(t=13, user="A@D", process="cmd.exe", event_type="LogOn"),
        event(t=14, user="A@D", process=None, event_type="Weird"),  # 1/5 = 0.2: not < 0.2
        event(t=DAY + 10, user="A@D", process="new.exe", event_type="Unseen"),
        event(t=DAY + 11, user="A@D", process="cmd.exe", event_type="LogOn"),
    ]
    df = _windows(rows, periods=periods)
    day0 = _one(df, user="A@D", start=0)
    day1 = _one(df, user="A@D", start=DAY)
    assert day0.n_rare_processes == 1  # evil.exe
    assert day0.n_rare_event_types == 0
    assert day1.n_rare_processes == 1  # new.exe
    assert day1.n_rare_event_types == 1  # Unseen


def test_labeled_events_are_left_out_of_the_rarity_fit():
    rows = [
        event(t=1, user="A@D", process="tool.exe"),
        event(t=2, user="B@D", process="tool.exe", label=True),  # would make it common
    ]
    df = _windows(rows, cfg=CFG.model_copy(update={"rare_process_max_users": 1}))
    assert _one(df, user="A@D").n_rare_processes == 1


def test_labels_and_techniques_are_carried_per_window():
    rows = [
        event(t=1, label=True, technique_ids=["T1003.001"]),
        event(t=2, label=True, technique_ids=["T1021.002", "T1003.001"]),
        event(t=3, label=False),
    ]
    w = _one(_windows(rows))
    assert w.n_labeled == 2
    assert list(w.technique_ids) == ["T1003.001", "T1021.002"]


def test_window_boundaries_and_configurable_length():
    rows = [event(t=H - 1), event(t=H)]
    assert len(_windows(rows)) == 2
    ten_min = CFG.model_copy(update={"window_seconds": 600})
    rows = [event(t=0), event(t=599), event(t=600)]
    df = _windows(rows, cfg=ten_min)
    assert sorted(df["n_events"]) == [1, 2]
    assert (df["window_end"] - df["window_start"]).dt.total_seconds().eq(600).all()


def test_otrf_windows_split_by_dataset_and_skip_unresolved_users():
    rows = [
        event(t=1, source="otrf", dataset_id="SDWIN-1", user="pg@D"),
        event(t=2, source="otrf", dataset_id="SDWIN-2", user="pg@D"),
        event(t=3, source="otrf", dataset_id="SDWIN-1", user=None),  # no user, no GUID
        event(t=4, source="otrf", dataset_id="SDWIN-1", user="pg@D", raw={"ProcessGuid": "{g}"}),
        event(t=5, source="otrf", dataset_id="SDWIN-1", user=None, raw={"ProcessGuid": "{g}"}),
        event(t=6, source="lanl", user="pg@D"),  # other source: not in this table
    ]
    df = _windows(rows, source="otrf")
    assert sorted(df["dataset_id"]) == ["SDWIN-1", "SDWIN-2"]
    assert df.set_index("dataset_id").loc["SDWIN-1", "n_events"] == 3  # backfilled one counts
    assert (df["split"] == "all").all()


def test_rows_validate_against_the_window_model():
    df = _windows([event(t=1), event(t=2, user="U2@DOM1")])
    for row in df.to_dict("records"):
        Window.model_validate({**row, "event_ids": list(row["event_ids"]),
                               "technique_ids": list(row["technique_ids"])})  # fmt: skip
    assert set(FEATURES) <= set(df.columns)
    assert df["window_id"].is_unique


def test_lanl_periods_split_post_baseline_days_in_half():
    rows = [event(t=d * DAY + 5) for d in range(2, 12)]  # days 2..11
    con = events_db(rows)
    p = periods_for(con, "lanl", baseline_days=3)
    assert (p.first_day, p.baseline_end_day, p.validation_end_day, p.last_day) == (2, 5, 8, 11)
    assert p.fit_end == datetime(1970, 1, 6)
    splits = [p.split_of(datetime(1970, 1, 1 + d)) for d in range(2, 12)]
    assert splits == ["baseline"] * 3 + ["validation"] * 3 + ["test"] * 4


def test_lanl_periods_use_an_explicit_validation_end_day():
    con = events_db([event(t=d * DAY + 5) for d in range(2, 12)])  # days 2..11
    p = periods_for(con, "lanl", baseline_days=3, validation_end_day=6)
    assert (p.baseline_end_day, p.validation_end_day) == (5, 7)
    splits = [p.split_of(datetime(1970, 1, 1 + d)) for d in range(2, 12)]
    assert splits == ["baseline"] * 3 + ["validation"] * 2 + ["test"] * 5


@pytest.mark.parametrize("end_day", [4, 11, 12])  # no validation day / no test day
def test_lanl_validation_end_day_must_leave_both_splits(end_day):
    con = events_db([event(t=d * DAY + 5) for d in range(2, 12)])
    with pytest.raises(ValueError, match="validation_end_day"):
        periods_for(con, "lanl", baseline_days=3, validation_end_day=end_day)


def test_lanl_periods_need_two_post_baseline_days():
    con = events_db([event(t=d * DAY) for d in range(4)])
    with pytest.raises(ValueError, match="at least 2"):
        periods_for(con, "lanl", baseline_days=3)


def test_otrf_periods_fit_everything():
    con = events_db([event(source="otrf", dataset_id="X")])
    assert periods_for(con, "otrf", baseline_days=7).split_of(datetime(2020, 1, 1)) == "all"


def test_machine_accounts_are_dropped_and_counted():
    from cerberus.features.windows import machine_account_drop

    rows = [
        event(t=1, source="otrf", dataset_id="S1", user="WORKSTATION5$@THESHIRE"),
        event(t=2, source="otrf", dataset_id="S1", user="WORKSTATION5$@THESHIRE"),
        event(t=H + 1, source="otrf", dataset_id="S1", user="MORDORDC$@THESHIRE"),
        event(t=3, source="otrf", dataset_id="S1", user="SYSTEM@NT AUTHORITY"),  # kept
        event(t=4, source="otrf", dataset_id="S1", user="pg$x@THESHIRE"),  # '$' not at end
    ]
    con = events_db(rows)
    df = build_windows(con, "otrf", CFG, ALL)
    assert set(df["user"]) == {"SYSTEM@NT AUTHORITY", "pg$x@THESHIRE"}
    assert machine_account_drop(con, "otrf", CFG) == (3, 2)

    keep = CFG.model_copy(update={"drop_machine_accounts": False})
    assert len(build_windows(con, "otrf", keep, ALL)) == 4
    assert machine_account_drop(con, "otrf", keep) == (0, 0)


def test_machine_accounts_do_not_count_toward_process_rarity():
    rows = [
        event(t=1, user="A@D", process="tool.exe"),
        event(t=2, user="B@D", process="tool.exe"),
        event(t=3, user="C1$@D", process="tool.exe"),  # dropped: tool.exe has 2 users, not 3
    ]
    cfg = CFG.model_copy(update={"rare_process_max_users": 2})
    df = build_windows(events_db(rows), "lanl", cfg, ALL)
    assert set(df["n_rare_processes"]) == {1}


def test_logon_shares_and_new_destination_share():
    from cerberus.features.windows import FEATURE_SETS, SHARE_FEATURES

    rows = [
        event(t=1, logon_type="Network", dst_host="C2"),
        event(t=2, logon_type="3", dst_host="C2"),
        event(t=3, logon_type="Interactive", dst_host="C3"),
        event(t=4, logon_type=None, dst_host="C4"),  # no logon type: not in the denominator
        event(t=H + 1, logon_type=None, dst_host="C2"),  # second window: C2 seen, C9 new
        event(t=H + 2, logon_type=None, dst_host="C9"),
    ]
    df = _windows(rows)
    w = _one(df, start=0)
    assert w.share_logon_network == pytest.approx(2 / 3)
    assert w.share_logon_interactive == pytest.approx(1 / 3)
    assert w.share_logon_remote_interactive == 0.0
    assert w.new_dst_share == 1.0  # C2, C3, C4 all new
    later = _one(df, start=H)
    assert later.new_dst_share == 0.5
    assert later.share_logon_network == 0.0  # no logon-typed events: 0, not NaN
    assert set(SHARE_FEATURES) <= set(FEATURES)
    assert set(FEATURE_SETS["all"]) - set(FEATURE_SETS["no_shares"]) == set(SHARE_FEATURES)
    assert "n_logon_network" in FEATURE_SETS["no_shares"]  # volume features stay
