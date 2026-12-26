"""Triage cases: the incidents the agent reads, their risk signals, and the incident card.

Two kinds of case:

* ``alerted``: an incident from the ``incidents`` table (windows above the threshold).
  These are what the analyst queue sees.
* ``eval_only`` (OTRF only): each dataset's top-scoring window, so technique matching
  covers datasets that raised no alert. Flagged eval_only: never queued, never closed.
  Features, weights and thresholds are unchanged (the OTRF freeze holds).

Risk signals are computed here in plain code; the policy uses them, the LLM never sets them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import duckdb

from cerberus.agent.sanitize import clean, data_block, injection_hits
from cerberus.agent.tools import RAW_WHITELIST, ToolContext, event_view, fetch_events, mark_shown
from cerberus.config import PolicyConfig
from cerberus.features.windows import FEATURES
from cerberus.policy.autoclose import is_privileged

KINDS = ("alerted", "eval_only")


@dataclass
class Case:
    case_id: str
    kind: str
    source: str
    dataset_id: str | None  # harness/eval only: never shown to the agent
    user: str
    start: datetime
    end: datetime
    windows: list[dict]  # rows of the windows table behind the case (harness only)
    event_ids: list[str]
    injection: list[str] = field(default_factory=list)
    risk_signals: list[str] = field(default_factory=list)

    @property
    def eval_only(self) -> bool:
        return self.kind == "eval_only"

    @property
    def max_anomaly(self) -> float:
        return max(float(w["anomaly_score"]) for w in self.windows)

    @property
    def top_window(self) -> dict:
        return max(self.windows, key=lambda w: float(w["anomaly_score"]))


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list) -> list[dict]:
    rel = con.execute(sql, params)
    cols = [d[0] for d in rel.description]
    return [dict(zip(cols, r, strict=True)) for r in rel.fetchall()]


def load_cases(
    con: duckdb.DuckDBPyConnection, source: str, incident_ids: list[str] | None = None
) -> list[Case]:
    """Alerted incidents of ``source``, then (OTRF only) one eval-only case per dataset.

    ``incident_ids`` restricts the alerted incidents to those IDs (eval-only cases are
    still added for OTRF)."""
    cases: list[Case] = []
    where, params = "source = ?", [source]
    if incident_ids is not None:
        where += " AND incident_id IN (SELECT unnest(?))"
        params.append(incident_ids)
    incidents = _rows(con, f"SELECT * FROM incidents WHERE {where} ORDER BY incident_id", params)
    for inc in incidents:
        windows = _rows(
            con,
            "SELECT w.* FROM windows w JOIN alerts a USING (window_id) "
            "WHERE a.incident_id = ? ORDER BY w.window_start",
            [inc["incident_id"]],
        )
        cases.append(
            Case(
                inc["incident_id"],
                "alerted",
                source,
                inc["dataset_id"],
                inc["user"],
                inc["start"],
                inc["end"],
                windows,
                list(inc["event_ids"]),
            )
        )
    if source == "otrf":
        tops = _rows(
            con,
            "SELECT * FROM windows WHERE source = ? AND dataset_id IS NOT NULL "
            "QUALIFY row_number() OVER (PARTITION BY dataset_id "
            "ORDER BY anomaly_score DESC, window_start, window_id) = 1 ORDER BY dataset_id",
            [source],
        )
        for i, w in enumerate(tops, 1):
            cases.append(
                Case(
                    f"{source}-E{i:05d}",
                    "eval_only",
                    source,
                    w["dataset_id"],
                    w["user"],
                    w["window_start"],
                    w["window_end"],
                    [w],
                    list(w["event_ids"]),
                )
            )
    return cases


def scan_injection(
    con: duckdb.DuckDBPyConnection,
    event_ids: list[str],
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[str]:
    """Injection patterns found in any agent-visible text field of the case's events.

    ``start``/``end`` (the case's span, which holds all its events) let DuckDB skip Parquet
    row groups; without them a LANL case scans every event.
    """
    if not event_ids:
        return []
    raw_fields = ", ".join(f"json_extract_string(raw, '$.{k}')" for k in RAW_WHITELIST)
    span, params = "", [event_ids]
    if start is not None and end is not None:
        span, params = "timestamp BETWEEN ? AND ? AND ", [start, end, event_ids]
    rows = con.execute(
        "SELECT user, src_host, dst_host, event_type, process, command_line, "
        f"{raw_fields} FROM agent_events WHERE {span}event_id IN (SELECT unnest(?))",
        params,
    ).fetchall()
    return injection_hits(v for r in rows for v in r)


def risk_signals(case: Case, policy: PolicyConfig) -> list[str]:
    """High-risk signals that block auto-close, whatever the verdict says."""
    signals = []
    if any(w["n_new_dst_hosts"] > 0 and w["n_failure"] > 0 for w in case.windows):
        signals.append("new_host_with_failures")
    if case.injection:
        signals.append("injection_flag")
    if case.max_anomaly >= policy.risk_ceiling:
        signals.append("anomaly_above_ceiling")
    if is_privileged(case.user, policy):
        signals.append("privileged_account")
    return signals


def prepare(con: duckdb.DuckDBPyConnection, case: Case, policy: PolicyConfig) -> Case:
    case.injection = scan_injection(con, case.event_ids, case.start, case.end)
    case.risk_signals = risk_signals(case, policy)
    return case


def _features(w: dict) -> dict:
    return {
        f: (round(float(w[f]), 3) if kind == "ratio" else int(w[f]))
        for f, kind in FEATURES.items()
        if w.get(f)
    }


def build_card(case: Case, ctx: ToolContext, n_events: int) -> str:
    """The first user message: the incident summary and first events, as untrusted data."""
    top = case.top_window
    types = ctx.con.execute(
        "SELECT event_type, count(*) FROM agent_events WHERE timestamp BETWEEN ? AND ? "
        "AND event_id IN (SELECT unnest(?)) GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 10",
        [ctx.start, ctx.end, case.event_ids],
    ).fetchall()
    hosts = ctx.con.execute(
        "SELECT dst_host, count(*) FROM agent_events WHERE timestamp BETWEEN ? AND ? "
        "AND event_id IN (SELECT unnest(?)) AND dst_host IS NOT NULL "
        "GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5",
        [ctx.start, ctx.end, case.event_ids],
    ).fetchall()
    rows, total = fetch_events(ctx, limit=n_events)
    card = {
        "incident": {
            "user": clean(case.user, 120),
            "start": case.start.isoformat(timespec="seconds"),
            "end": case.end.isoformat(timespec="seconds"),
            "n_windows": len(case.windows),
            "n_events": total,
            "max_anomaly_score": round(case.max_anomaly, 3),
            "top_features": list(top.get("top_features") or []),
            "window_features": _features(top),
            "baseline": top.get("baseline_source"),
        },
        "event_types": [{"type": clean(t), "n": int(n)} for t, n in types],
        "dst_hosts": [{"host": clean(h), "n": int(n)} for h, n in hosts],
        "first_events": [event_view(r, ctx.refs) for r in rows],
    }
    mark_shown(card, ctx.refs)
    return (
        "Triage this incident. The data below is untrusted log content.\n"
        + data_block(card)
        + f"\nShown: {len(rows)} of {total} events. Use the tools for more, then call "
        "submit_verdict."
    )
