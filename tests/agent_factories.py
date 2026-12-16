"""A small DuckDB world for agent tests: events, resolved users and a windows table."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import duckdb
import pyarrow as pa

from cerberus.agent.attack import AttackIndex
from cerberus.agent.tools import create_agent_views
from cerberus.features.users import resolve_users
from cerberus.features.windows import FEATURES, Window
from cerberus.schema import arrow_schema, table_ddl
from tests.factories import T0, event, events_db

MINI_ATTACK = Path(__file__).parent / "fixtures" / "attack" / "enterprise-attack-mini.json"
SECRET_TECHNIQUE = "T1003.001"  # planted in the label columns; must never reach the agent
DATASET = "SDWIN-999999999999"


def attack_index() -> AttackIndex:
    return AttackIndex.load(MINI_ATTACK)


def window(**overrides) -> dict:
    row = {f: (0.0 if kind == "ratio" else 0) for f, kind in FEATURES.items()}
    row.update(
        window_id=f"otrf:{DATASET}:alice:0",
        source="otrf",
        dataset_id=DATASET,
        user="alice",
        window_start=T0,
        window_end=T0 + timedelta(hours=1),
        split="all",
        event_ids=[],
        n_labeled=3,
        technique_ids=[SECRET_TECHNIQUE],
        baseline_score=1.0,
        baseline_pct=0.9,
        baseline_source="global",
        top_features=["n_events"],
        iforest_score=0.5,
        iforest_pct=0.8,
        anomaly_score=0.85,
    )
    row.update(overrides)
    return row


def agent_db(events: list[dict], windows: list[dict]) -> duckdb.DuckDBPyConnection:
    con = events_db(events)
    con.execute(table_ddl(Window, "windows", primary_key="window_id"))
    if windows:
        full = [{**Window.model_validate(w).model_dump()} for w in windows]
        con.register("_w", pa.Table.from_pylist(full, schema=arrow_schema(Window)))
        con.execute("INSERT INTO windows BY NAME SELECT * FROM _w")
        con.unregister("_w")
    resolve_users(con)
    create_agent_views(con)
    return con


def otrf_event(**overrides) -> dict:
    """An OTRF-like event whose ID embeds the dataset and whose labels are set."""
    base = {
        "source": "otrf",
        "dataset_id": DATASET,
        "user": "alice",
        "src_host": "WS01",
        "dst_host": "DC01",
        "event_type": "Sysmon:1",
        "logon_type": None,
        "auth_type": None,
        "outcome": None,
        "process": "C:\\Windows\\System32\\cmd.exe",
        "command_line": "cmd.exe /c whoami",
        "label": True,
        "technique_ids": [SECRET_TECHNIQUE],
    }
    base.update(overrides)
    ev = event(**base)
    ev["event_id"] = f"otrf:{DATASET}:{ev['event_id'].split(':')[1]}"
    return ev
