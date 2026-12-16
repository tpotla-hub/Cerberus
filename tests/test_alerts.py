import json
from datetime import timedelta

import duckdb
import pandas as pd

from cerberus.features.windows import FEATURES, WINDOW_LABEL_COLUMNS
from cerberus.schema import LABEL_COLUMNS
from cerberus.scoring.alerts import Alert, Incident, build_alerts, write_results
from tests.factories import T0

H = 3600


def _scored(rows):
    out = []
    for i, r in enumerate(rows):
        start = T0 + timedelta(hours=r["hour"])
        out.append(
            {
                "window_id": f"{r.get('source', 'lanl')}:w{i}",
                "source": r.get("source", "lanl"),
                "dataset_id": r.get("dataset_id"),
                "user": r.get("user", "U1@D"),
                "window_start": start,
                "window_end": start + timedelta(hours=1),
                "split": "test",
                **{f: (0.5 if k == "ratio" else 3) for f, k in FEATURES.items()},
                "event_ids": [f"e{i}a", f"e{i}b"],
                "n_labeled": 1,
                "technique_ids": ["T1003.001"],
                "anomaly_score": r["score"],
                "baseline_score": 1.0,
                "baseline_pct": 0.5,
                "iforest_score": 0.4,
                "iforest_pct": 0.6,
                "baseline_source": "global",
                "top_features": ["n_events"],
            }
        )
    return pd.DataFrame(out)


def test_only_windows_at_or_above_threshold_alert():
    df = _scored([{"hour": 0, "score": 0.9}, {"hour": 5, "score": 0.5}, {"hour": 9, "score": 0.7}])
    alerts, _ = build_alerts(df, threshold=0.7, window_seconds=H, max_gap_windows=1)
    assert sorted(alerts["anomaly_score"]) == [0.7, 0.9]


def test_nearby_windows_of_one_user_form_one_incident():
    df = _scored(
        [
            {"hour": 0, "score": 0.9},
            {"hour": 1, "score": 0.9},  # adjacent
            {"hour": 3, "score": 0.9},  # one empty window between: still joined (gap = 1)
            {"hour": 6, "score": 0.9},  # two empty windows: new incident
            {"hour": 1, "score": 0.9, "user": "U2@D"},  # other user: own incident
            {"hour": 0, "score": 0.9, "source": "otrf", "dataset_id": "SDWIN-2"},
            {"hour": 1, "score": 0.9, "source": "otrf", "dataset_id": "SDWIN-3"},  # other dataset
        ]
    )
    alerts, incidents = build_alerts(df, threshold=0.5, window_seconds=H, max_gap_windows=1)
    assert len(incidents) == 5
    sizes = incidents.set_index("incident_id")["n_alerts"].to_dict()
    assert sorted(sizes.values()) == [1, 1, 1, 1, 3]
    big = incidents[incidents["n_alerts"] == 3].iloc[0]
    assert big["start"] == T0 and big["end"] == T0 + timedelta(hours=4)
    assert len(big["event_ids"]) == 6 and big["n_events"] == 9
    assert alerts["alert_id"].is_unique and alerts["incident_id"].notna().all()


def test_zero_gap_only_joins_adjacent_windows():
    df = _scored([{"hour": 0, "score": 1}, {"hour": 1, "score": 1}, {"hour": 3, "score": 1}])
    _, incidents = build_alerts(df, threshold=0.5, window_seconds=H, max_gap_windows=0)
    assert sorted(incidents["n_alerts"]) == [1, 2]


def test_alerts_carry_a_feature_snapshot_and_no_label_columns():
    df = _scored([{"hour": 0, "score": 0.9}])
    alerts, incidents = build_alerts(df, threshold=0.5, window_seconds=H, max_gap_windows=1)
    snap = json.loads(alerts.iloc[0]["features"])
    assert set(snap) == set(FEATURES) and snap["n_events"] == 3
    banned = set(LABEL_COLUMNS) | set(WINDOW_LABEL_COLUMNS) | {"label"}
    assert not banned & set(Alert.model_fields)
    assert not banned & set(Incident.model_fields)
    assert not banned & set(alerts.columns) and not banned & set(incidents.columns)


def test_write_results_replaces_one_source_only():
    con = duckdb.connect()
    lanl = _scored([{"hour": 0, "score": 0.9}])
    otrf = _scored([{"hour": 0, "score": 0.9, "source": "otrf", "dataset_id": "SDWIN-1"}])
    for src, df in (("lanl", lanl), ("otrf", otrf)):
        a, i = build_alerts(df, threshold=0.5, window_seconds=H, max_gap_windows=1)
        write_results(con, src, {"windows": df, "alerts": a, "incidents": i})
    a, i = build_alerts(lanl.iloc[0:0], threshold=0.5, window_seconds=H, max_gap_windows=1)
    write_results(con, "lanl", {"windows": lanl, "alerts": a, "incidents": i})  # rerun: 0 alerts

    counts = con.execute("SELECT source, count(*) FROM alerts GROUP BY 1 ORDER BY 1").fetchall()
    assert counts == [("otrf", 1)]
    assert con.execute("SELECT count(*) FROM windows").fetchall()[0][0] == 2
    ev = con.execute("SELECT event_ids FROM incidents WHERE source = 'otrf'").fetchall()[0][0]
    assert ev == ["e0a", "e0b"]


def test_write_results_recreates_a_table_with_an_old_schema(caplog):
    con = duckdb.connect()
    con.execute("CREATE TABLE alerts (alert_id VARCHAR, source VARCHAR)")  # an older schema
    con.execute("INSERT INTO alerts VALUES ('old-1', 'lanl')")
    df = _scored([{"hour": 0, "score": 0.9, "source": "otrf", "dataset_id": "SDWIN-1"}])
    a, _ = build_alerts(df, threshold=0.5, window_seconds=H, max_gap_windows=1)
    write_results(con, "otrf", {"alerts": a})
    assert "old schema" in caplog.text
    assert con.execute("SELECT source FROM alerts").fetchall() == [("otrf",)]
    cols = [r[0] for r in con.execute("DESCRIBE alerts").fetchall()]
    assert cols == list(Alert.model_fields)
