from datetime import datetime

import duckdb
import pyarrow as pa
import pytest
from pydantic import ValidationError

from cerberus.config import load_settings
from cerberus.schema import ARROW_SCHEMA, COLUMNS, EVENTS_DDL, Event, conform, validate_rows


def _row(**overrides):
    row = {
        "event_id": "lanl:1",
        "timestamp": datetime(1970, 1, 1, 0, 0, 1),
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
        "raw": "{}",
        "label": False,
        "technique_ids": [],
    }
    row.update(overrides)
    return row


def test_arrow_schema_matches_model_fields():
    assert tuple(ARROW_SCHEMA.names) == COLUMNS
    assert ARROW_SCHEMA.field("technique_ids").type == pa.list_(pa.string())
    assert not ARROW_SCHEMA.field("event_id").nullable
    assert ARROW_SCHEMA.field("label").nullable


def test_duckdb_table_matches_arrow_schema():
    con = duckdb.connect()
    con.execute(EVENTS_DDL)
    cols = [r[0] for r in con.execute("DESCRIBE events").fetchall()]
    assert tuple(cols) == COLUMNS
    table = conform(pa.Table.from_pylist([_row()]))
    con.register("batch", table)
    con.execute("INSERT INTO events SELECT * FROM batch")
    assert con.execute("SELECT count(*) FROM events").fetchall()[0][0] == 1


def test_conform_reorders_and_rejects_missing_columns():
    row = _row()
    reordered = pa.Table.from_pylist([dict(reversed(list(row.items())))])
    assert conform(reordered).schema == ARROW_SCHEMA
    del row["raw"]
    with pytest.raises(ValueError, match="raw"):
        conform(pa.Table.from_pylist([row]))


def test_model_rejects_unknown_fields():
    with pytest.raises(ValidationError):
        Event.model_validate(_row(extra_field=1))
    validate_rows(conform(pa.Table.from_pylist([_row()])))


def test_default_config_loads():
    s = load_settings()
    assert 0 < s.lanl.user_sample_rate < 1
    assert s.lanl.baseline_days == 7
    assert s.paths.processed_lanl.is_absolute()


def test_sql_literal_escapes_quotes():
    from cerberus.db import sql_literal

    assert sql_literal("a'b") == "'a''b'"
    assert duckdb.sql(f"SELECT {sql_literal(chr(39) + 'x')}").fetchall()[0][0] == "'x"
