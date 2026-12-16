"""Alerts (windows above the threshold) and incidents (nearby alerts of one user).

Alerts and incidents carry no label columns: the LLM agent reads them later, and must
never see labels. Evaluation joins labels back from the windows table.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime

import duckdb
import pandas as pd
import pyarrow as pa
from pydantic import BaseModel, ConfigDict

from cerberus.features.windows import FEATURES, Window
from cerberus.schema import arrow_schema, table_ddl

log = logging.getLogger(__name__)


class Alert(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alert_id: str
    incident_id: str
    window_id: str
    source: str
    dataset_id: str | None
    user: str
    window_start: datetime
    window_end: datetime
    split: str
    anomaly_score: float
    baseline_score: float
    baseline_pct: float
    iforest_score: float
    iforest_pct: float
    baseline_source: str
    top_features: list[str]
    features: str  # JSON snapshot of the window's feature values
    event_ids: list[str]
    n_events: int


class Incident(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_id: str
    source: str
    dataset_id: str | None
    user: str
    start: datetime
    end: datetime
    n_alerts: int
    max_anomaly_score: float
    alert_ids: list[str]
    event_ids: list[str]
    n_events: int


TABLES: dict[str, tuple[type[BaseModel], str]] = {
    "windows": (Window, "window_id"),
    "alerts": (Alert, "alert_id"),
    "incidents": (Incident, "incident_id"),
}


def build_alerts(
    scored: pd.DataFrame, threshold: float, window_seconds: int, max_gap_windows: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Alert on windows with ``anomaly_score >= threshold`` and group them into incidents.

    Alerts of the same (source, dataset, user) join one incident when the next window
    starts at most ``max_gap_windows`` windows after the previous one ends.
    """
    hits = scored[scored["anomaly_score"] >= threshold].copy()
    hits["ds_key"] = hits["dataset_id"].fillna("")
    hits = hits.sort_values(["source", "ds_key", "user", "window_start"]).reset_index(drop=True)
    max_gap = pd.Timedelta(seconds=window_seconds * max_gap_windows)

    incident_no, prev = 0, None
    incident_ids: list[str] = []
    for row in hits.itertuples():
        key = (row.source, row.ds_key, row.user)
        if prev is None or key != prev[0] or row.window_start - prev[1] > max_gap:
            incident_no += 1
        incident_ids.append(f"{row.source}-I{incident_no:05d}")
        prev = (key, row.window_end)

    hits["incident_id"] = incident_ids
    hits["alert_id"] = [f"{s}-A{i + 1:06d}" for i, s in enumerate(hits["source"])]
    hits["features"] = [
        json.dumps({f: (float(r[f]) if FEATURES[f] == "ratio" else int(r[f])) for f in FEATURES})
        for r in hits.to_dict("records")
    ]
    alerts = hits[list(Alert.model_fields)]

    incidents = (
        hits.groupby("incident_id", sort=True)
        .agg(
            source=("source", "first"),
            dataset_id=("dataset_id", "first"),
            user=("user", "first"),
            start=("window_start", "min"),
            end=("window_end", "max"),
            n_alerts=("alert_id", "size"),
            max_anomaly_score=("anomaly_score", "max"),
            alert_ids=("alert_id", list),
            event_ids=("event_ids", lambda s: [e for ids in s for e in ids]),
            n_events=("n_events", "sum"),
        )
        .reset_index()
    )[list(Incident.model_fields)]
    return alerts, incidents


def _to_arrow(df: pd.DataFrame, model: type[BaseModel]) -> pa.Table:
    cols = list(model.model_fields)
    data = df[cols].copy()
    schema = arrow_schema(model)
    for field in schema:
        if pa.types.is_list(field.type):
            data[field.name] = [list(v) if v is not None else [] for v in data[field.name]]
    data = data.astype(object).where(data.notna(), None)
    return pa.Table.from_pandas(data, schema=schema, preserve_index=False)


def write_results(con: duckdb.DuckDBPyConnection, source: str, frames: dict[str, pd.DataFrame]):
    """Replace one source's rows in the windows, alerts and incidents tables.

    These tables are derived data. If a stored table's columns no longer match its model
    (the schema changed), it is dropped and recreated: other sources must be rescored.
    """
    for name, df in frames.items():
        model, key = TABLES[name]
        existing = [
            r[0]
            for r in con.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = ? AND table_schema = current_schema() "
                "ORDER BY ordinal_position",
                [name],
            ).fetchall()
        ]
        if existing and existing != list(model.model_fields):
            log.warning("table %s has an old schema; recreating it (rescore other sources)", name)
            con.execute(f"DROP TABLE {name}")
        con.execute(table_ddl(model, name, primary_key=key))
        con.execute(f"DELETE FROM {name} WHERE source = ?", [source])
        con.register("_frame", _to_arrow(df, model))
        con.execute(f"INSERT INTO {name} BY NAME SELECT * FROM _frame")
        con.unregister("_frame")
