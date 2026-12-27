"""Shared plumbing for the two paid evaluation scripts: gateways (live or dry run),
historical per-case costs for estimates, and the strict "every case valid" check."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field

import duckdb

from cerberus.agent.llm import CacheOnlyBackend, LLMGateway, make_backend
from cerberus.agent.triage import VerdictRow
from cerberus.config import Settings


@dataclass
class Gateways:
    """Makes one gateway per (run, prompt label); dry runs answer from the disk cache only."""

    settings: Settings
    model: str
    live: bool
    budget: float
    con: duckdb.DuckDBPyConnection | None = None
    made: list[LLMGateway] = field(default_factory=list)
    _backend: object = None

    def __post_init__(self) -> None:
        if self.live:
            cfg = self.settings.llm.model_copy(update={"backend": "anthropic", "model": self.model})
            self._backend = make_backend(cfg, os.environ)  # ApiNotAllowed without the env flag
        else:
            self._backend = CacheOnlyBackend(self.model)

    def remaining(self) -> float:
        return self.budget - sum(g.spent_usd for g in self.made)

    def make(self, run_id: str, prompt_version: str) -> LLMGateway:
        g = LLMGateway(
            self._backend,
            self.settings.llm.prices[self.model],
            self.remaining() if self.live else 1e9,
            run_id,
            prompt_version,
            cache_dir=self.settings.paths.llm_cache,
            con=self.con if self.live else None,
        )
        self.made.append(g)
        return g


def case_costs(con: duckdb.DuckDBPyConnection, model: str, run_like: tuple[str, ...]) -> dict:
    """(run_id, incident_id) -> live cost of earlier cases on ``model`` in matching runs."""
    where = " OR ".join("run_id LIKE ?" for _ in run_like)
    rows = con.execute(
        f"SELECT run_id, incident_id, sum(cost_usd) FROM llm_calls WHERE model = ? AND ({where}) "
        "AND NOT cache_hit AND error IS NULL GROUP BY ALL HAVING sum(cost_usd) > 0",
        [model, *run_like],
    ).fetchall()
    return {(r, i): float(c) for r, i, c in rows}


@dataclass(frozen=True)
class Estimate:
    n_live: int
    mean: float
    worst: float

    def line(self, label: str) -> str:
        return (
            f"  {label:<34} {self.n_live:>3} live cases   mean ${self.mean:.3f}   "
            f"worst ${self.worst:.3f}"
        )


def missing(rows: list[VerdictRow]) -> list[VerdictRow]:
    return [r for r in rows if r.status != "ok"]


def needs_live(rows: list[VerdictRow]) -> list[VerdictRow]:
    return [r for r in rows if r.status == "error" and "cache miss" in (r.error or "")]


ProgressFn = Callable[[int, int, VerdictRow], None]
