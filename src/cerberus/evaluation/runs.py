"""Bookkeeping for the paid evaluation runs (milestone 7): one shared budget, completion marks.

Both paid scripts (eval/injection_tests.py, eval/final_check.py) write their verdicts to
``eval_verdicts`` (never ``verdicts``, so the analyst queue is untouched), log calls with
run IDs starting ``eval-``, and record a run in ``eval_runs`` only once every case has a
valid verdict. The cap ``evaluation.budget_usd`` covers all ``eval-`` runs together.
"""

from __future__ import annotations

import duckdb

EVAL_TABLE = "eval_verdicts"
RUNS_TABLE = "eval_runs"
RUN_PREFIX = "eval-"


def _tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    return {r[0] for r in con.execute("SHOW TABLES").fetchall()}


def eval_spent(con: duckdb.DuckDBPyConnection) -> float:
    """Dollars already spent by every evaluation run (live calls in ``llm_calls``)."""
    if "llm_calls" not in _tables(con):
        return 0.0
    return float(
        con.execute(
            "SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id LIKE ?",
            [RUN_PREFIX + "%"],
        ).fetchall()[0][0]
    )


def remaining_budget(con: duckdb.DuckDBPyConnection, cap: float) -> float:
    return max(0.0, cap - eval_spent(con))


def mark_complete(con: duckdb.DuckDBPyConnection, run_id: str, kind: str, report: str) -> None:
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (run_id VARCHAR PRIMARY KEY, kind VARCHAR "
        "NOT NULL, completed_at TIMESTAMP NOT NULL, report VARCHAR)"
    )
    con.execute(
        f"INSERT OR REPLACE INTO {RUNS_TABLE} VALUES (?, ?, now()::TIMESTAMP, ?)",
        [run_id, kind, report],
    )


def latest_complete(con: duckdb.DuckDBPyConnection, kind: str) -> str | None:
    if RUNS_TABLE not in _tables(con):
        return None
    rows = con.execute(
        f"SELECT run_id FROM {RUNS_TABLE} WHERE kind = ? ORDER BY completed_at DESC LIMIT 1",
        [kind],
    ).fetchall()
    return rows[0][0] if rows else None
