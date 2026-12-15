"""DuckDB access to the normalized events stored as Parquet."""

from __future__ import annotations

from pathlib import Path

import duckdb

from cerberus.schema import COLUMNS, EVENTS_DDL


def parquet_glob(directory: Path) -> str:
    return str(directory / "**" / "*.parquet")


def sql_literal(text: str) -> str:
    """Quote a string as a SQL literal, for statements that can't take parameters (views)."""
    return "'" + text.replace("'", "''") + "'"


def load_events_table(
    con: duckdb.DuckDBPyConnection, parquet_dirs: list[Path]
) -> duckdb.DuckDBPyConnection:
    """Create the ``events`` table from the schema DDL and fill it from Parquet folders."""
    con.execute(EVENTS_DDL)
    cols = ", ".join(COLUMNS)
    for d in parquet_dirs:
        if any(d.rglob("*.parquet")):
            con.execute(
                f"INSERT INTO events SELECT {cols} FROM read_parquet(?, hive_partitioning=false)",
                [parquet_glob(d)],
            )
    return con
