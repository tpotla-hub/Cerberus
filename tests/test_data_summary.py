import importlib.util
from pathlib import Path

import duckdb

from cerberus.db import load_events_table
from cerberus.ingest.lanl import ingest_lanl
from cerberus.ingest.otrf import ingest_otrf

_spec = importlib.util.spec_from_file_location(
    "data_summary", Path(__file__).parents[1] / "scripts" / "data_summary.py"
)
data_summary = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data_summary)


def test_summary_on_fixture_outputs(lanl_raw, otrf_raw, tmp_path, capsys):
    auth, redteam = lanl_raw
    lanl_out, otrf_out = tmp_path / "p_lanl", tmp_path / "p_otrf"
    ingest_lanl(auth, redteam, lanl_out, seed=7, user_sample_rate=0.0, baseline_days=7)
    ingest_otrf(otrf_raw, otrf_out, ["SDWIN-000000000001"])

    s = data_summary.summarize(lanl_out, otrf_out, redteam)
    assert s["rows_per_source"] == {"lanl": 9, "otrf": 6}
    assert s["lanl_users_kept"] == 1
    assert (s["redteam_rows_in_file"], s["redteam_rows_matched"]) == (3, 2)
    assert s["lanl_labeled_auth_events"] == 3
    assert s["lanl_day_range"] == [0, 4]
    assert s["otrf_events_per_dataset"][0]["events"] == 6

    data_summary.print_summary(s)
    assert "red-team rows matched" in capsys.readouterr().out

    # both loaders' output fits the one DuckDB events table
    con = load_events_table(duckdb.connect(), [lanl_out, otrf_out])
    assert con.execute("SELECT count(*) FROM events").fetchall()[0][0] == 15


def test_summary_with_no_data(tmp_path):
    s = data_summary.summarize(tmp_path / "a", tmp_path / "b", tmp_path / "rt.gz")
    assert s == {"rows_per_source": {}}


def test_events_view_over_parquet_and_empty(lanl_raw, otrf_raw, tmp_path):
    from cerberus.db import create_events_view

    auth, redteam = lanl_raw
    ingest_lanl(auth, redteam, tmp_path / "l", seed=7, user_sample_rate=0.0, baseline_days=7)
    ingest_otrf(otrf_raw, tmp_path / "o", ["SDWIN-000000000001"])
    con = duckdb.connect()
    assert create_events_view(con, [tmp_path / "l", tmp_path / "o"]) == 2
    assert con.execute("SELECT count(*) FROM events").fetchall()[0][0] == 15

    empty = duckdb.connect()
    assert create_events_view(empty, [tmp_path / "missing"]) == 0
    assert empty.execute("SELECT count(*) FROM events").fetchall()[0][0] == 0
