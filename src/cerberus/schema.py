"""The one normalized events schema.

``Event`` (Pydantic) is the single definition. The DuckDB table definition and the Arrow
schema used for Parquet are both generated from its fields, so the three cannot drift.
Every loader conforms its output to ``ARROW_SCHEMA`` before writing.
"""

from __future__ import annotations

import types
import typing
from datetime import datetime

import pyarrow as pa
from pydantic import BaseModel, ConfigDict, Field


class Event(BaseModel):
    """One normalized security event."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(description="Deterministic, unique: '<source>:<file ordinal>'.")
    timestamp: datetime = Field(description="UTC. LANL: epoch 0 + relative seconds.")
    source: str = Field(description="'lanl' or 'otrf'.")
    dataset_id: str | None = Field(None, description="OTRF dataset ID; null for LANL.")
    user: str | None = Field(None, description="Acting account as user@domain.")
    src_host: str | None = None
    dst_host: str | None = None
    event_type: str | None = Field(
        None, description="LANL: auth orientation. Windows: '<channel>:<event id>'."
    )
    logon_type: str | None = None
    auth_type: str | None = None
    outcome: str | None = Field(None, description="'success', 'failure' or null.")
    process: str | None = None
    command_line: str | None = None
    raw: str = Field(description="The original record as a JSON object string.")
    label: bool | None = Field(
        None, description="LANL: red-team match. OTRF: null (labels are dataset-level)."
    )
    technique_ids: list[str] = Field(
        default_factory=list, description="ATT&CK IDs. OTRF: weak, from dataset metadata."
    )


# Columns the LLM agent's tools must never see (enforced from milestone 4 on).
LABEL_COLUMNS: tuple[str, ...] = ("label", "technique_ids")

_ARROW_TYPES: dict[type, pa.DataType] = {
    str: pa.string(),
    bool: pa.bool_(),
    int: pa.int64(),
    float: pa.float64(),
    datetime: pa.timestamp("us"),
}
_DUCKDB_TYPES: dict[type, str] = {
    str: "VARCHAR",
    bool: "BOOLEAN",
    int: "BIGINT",
    float: "DOUBLE",
    datetime: "TIMESTAMP",
}


def _unwrap(annotation: object) -> tuple[object, bool]:
    """Return (inner type, nullable) for ``X | None`` annotations."""
    if isinstance(annotation, types.UnionType) or typing.get_origin(annotation) is typing.Union:
        args = [a for a in typing.get_args(annotation) if a is not type(None)]
        return args[0], True
    return annotation, False


def _column_types(model: type[BaseModel]) -> list[tuple[str, pa.DataType, str, bool]]:
    out = []
    for name, field in model.model_fields.items():
        inner, nullable = _unwrap(field.annotation)
        if typing.get_origin(inner) is list:
            (item,) = typing.get_args(inner)
            arrow_t, duck_t = pa.list_(_ARROW_TYPES[item]), f"{_DUCKDB_TYPES[item]}[]"
        else:
            arrow_t, duck_t = _ARROW_TYPES[inner], _DUCKDB_TYPES[inner]
        out.append((name, arrow_t, duck_t, nullable))
    return out


def arrow_schema(model: type[BaseModel]) -> pa.Schema:
    """The Arrow schema matching a Pydantic model's fields, in order."""
    return pa.schema(
        [pa.field(n, arrow_t, nullable=null) for n, arrow_t, _, null in _column_types(model)]
    )


def table_ddl(model: type[BaseModel], table: str, primary_key: str | None = None) -> str:
    """``CREATE TABLE IF NOT EXISTS`` for a Pydantic model's fields."""
    return (
        f"CREATE TABLE IF NOT EXISTS {table} (\n"
        + ",\n".join(
            f'    "{name}" {duck_t}{"" if nullable else " NOT NULL"}'
            + (" PRIMARY KEY" if name == primary_key else "")
            for name, _, duck_t, nullable in _column_types(model)
        )
        + "\n)"
    )


def insert_sql(model: type[BaseModel], table: str, replace: bool = False) -> str:
    """A parameterized INSERT of every model field, with quoted column names."""
    cols = list(model.model_fields)
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    names = ", ".join(f'"{c}"' for c in cols)
    return f"{verb} INTO {table} ({names}) VALUES ({', '.join('?' * len(cols))})"


def conform_to(table: pa.Table, model: type[BaseModel]) -> pa.Table:
    """Select a model's columns in order and cast them to its Arrow schema."""
    cols = list(model.model_fields)
    missing = set(cols) - set(table.column_names)
    if missing:
        raise ValueError(f"table is missing schema columns: {sorted(missing)}")
    return table.select(cols).cast(arrow_schema(model))


COLUMNS: tuple[str, ...] = tuple(Event.model_fields)
ARROW_SCHEMA: pa.Schema = arrow_schema(Event)
EVENTS_DDL: str = table_ddl(Event, "events", primary_key="event_id")


def conform(table: pa.Table) -> pa.Table:
    """Select the events columns in order and cast them to ``ARROW_SCHEMA``."""
    return conform_to(table, Event)


def validate_rows(table: pa.Table, limit: int = 50) -> None:
    """Validate the first ``limit`` rows against the Pydantic model (cheap spot check)."""
    for row in table.slice(0, limit).to_pylist():
        Event.model_validate(row)
