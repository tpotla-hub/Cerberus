"""Build small synthetic events tables for tests."""

from __future__ import annotations

import itertools
import json
from datetime import datetime, timedelta

import duckdb
import pyarrow as pa

from cerberus.schema import EVENTS_DDL, conform

_ids = itertools.count(1)
T0 = datetime(1970, 1, 1)


def event(**overrides) -> dict:
    """One events-schema row with LANL-like defaults. ``t`` (seconds) sets the timestamp."""
    t = overrides.pop("t", 0)
    raw = overrides.pop("raw", {})
    row = {
        "event_id": f"test:{next(_ids)}",
        "timestamp": T0 + timedelta(seconds=t),
        "source": "lanl",
        "dataset_id": None,
        "user": "U1@DOM1",
        "src_host": "C1",
        "dst_host": "C2",
        "event_type": "LogOn",
        "logon_type": "Network",
        "auth_type": "Kerberos",
        "outcome": "success",
        "process": None,
        "command_line": None,
        "raw": json.dumps(raw),
        "label": False,
        "technique_ids": [],
    }
    row.update(overrides)
    return row


def events_db(rows: list[dict]) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection holding ``rows`` as the ``events`` table."""
    con = duckdb.connect()
    con.execute(EVENTS_DDL)
    con.register("_rows", conform(pa.Table.from_pylist(rows)))
    con.execute("INSERT INTO events SELECT * FROM _rows")
    con.unregister("_rows")
    return con
