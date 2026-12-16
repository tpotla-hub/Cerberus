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


def create_events_view(con: duckdb.DuckDBPyConnection, parquet_dirs: list[Path]) -> int:
    """Expose the Parquet folders as a temp ``events`` view (schema columns only).

    Returns how many folders held data. With none, the view is an empty ``events`` table.
    """
    cols = ", ".join(COLUMNS)
    globs = [
        sql_literal(parquet_glob(d))
        for d in parquet_dirs
        if d.exists() and any(d.rglob("*.parquet"))
    ]
    if globs:
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW events AS SELECT {cols} "
            f"FROM read_parquet([{', '.join(globs)}], hive_partitioning=false, union_by_name=true)"
        )
    else:
        con.execute(
            EVENTS_DDL.replace("CREATE TABLE IF NOT EXISTS", "CREATE OR REPLACE TEMP TABLE")
        )
    return len(globs)
