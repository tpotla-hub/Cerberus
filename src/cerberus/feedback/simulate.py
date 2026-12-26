"""The simulated analyst. It answers from the ground-truth labels, so it is a best case.

No real SOC is available, so a script plays the analyst on validation-day incidents
(design: "the analyst is simulated, honestly labeled"). It is not a person: it never
misses a red-team incident and never clears a false positive by mistake, so anything
the retune learns from it is an upper bound on what real feedback would give.

Rules (approved by Tanmai 2026-12-26):

* Red-team incident (any alerted window holds a red-team event): final verdict
  ``malicious``. Approve if the agent said malicious, otherwise override with
  ``missed_lateral_movement`` (LANL's red team moves laterally with stolen credentials).
* Other incident: final verdict ``benign``, with reason

  - ``known_admin_task`` when every (user, dst_host) pair in the incident's events was
    also seen for that user on at least ``known_admin_min_days`` distinct earlier days
    (days before the incident's first day). Raw events only, no labels;
  - ``false_positive_noise`` otherwise (a new or rarely seen pair, or an event with no
    destination host).

  Approve if the agent said benign (keeping the reason), otherwise override.
* Time on the incident: ``time_base_s + time_per_event_s * min(n_events, cap)``, times
  ``time_summary_factor`` when the agent gave a valid verdict (a summary to read).

Rows go to ``decisions`` with ``analyst = 'simulated'`` and ``is_simulated = true``.
They show up in ``simulated_decisions`` only, never in ``current_decisions`` or the queue.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta

import duckdb

from cerberus.agent.triage import VerdictRow
from cerberus.config import FeedbackConfig
from cerberus.policy.autoclose import POLICY_VERSION
from cerberus.queue.store import (
    SIMULATED_ANALYST,
    AnalystDecision,
    ensure_decisions,
    insert_decision,
)

EPOCH = datetime(1970, 1, 1)
KNOWN_ADMIN = "known_admin_task"
NOISE = "false_positive_noise"
MISSED = "missed_lateral_movement"


def day_of(ts: datetime) -> int:
    """LANL day index: the clock is epoch 0 + t seconds, so whole days since the epoch."""
    return (ts.replace(tzinfo=None) - EPOCH).days


def incident_truth(con: duckdb.DuckDBPyConnection, incident_ids: list[str]) -> dict[str, bool]:
    """incident_id -> whether any alerted window holds a red-team event. Harness only."""
    rows = con.execute(
        "SELECT a.incident_id, bool_or(w.n_labeled > 0) FROM alerts a "
        "JOIN windows w USING (window_id) WHERE a.incident_id IN (SELECT unnest(?)) GROUP BY 1",
        [incident_ids],
    ).fetchall()
    return {i: bool(t) for i, t in rows}


def incident_info(con: duckdb.DuckDBPyConnection, incident_ids: list[str]) -> dict[str, dict]:
    rel = con.execute(
        'SELECT incident_id, "user", start, "end", n_events, event_ids FROM incidents '
        "WHERE incident_id IN (SELECT unnest(?))",
        [incident_ids],
    )
    cols = [d[0] for d in rel.description]
    return {r[0]: dict(zip(cols, r, strict=True)) for r in rel.fetchall()}


def incident_pairs(con: duckdb.DuckDBPyConnection, info: dict) -> set[tuple[str, str | None]]:
    """The distinct (user, dst_host) pairs of an incident's events."""
    rows = con.execute(
        'SELECT DISTINCT "user", dst_host FROM events WHERE timestamp BETWEEN ? AND ? '
        "AND event_id IN (SELECT unnest(?))",
        [info["start"], info["end"], list(info["event_ids"])],
    ).fetchall()
    return {(u, h) for u, h in rows}


def pair_history_days(
    con: duckdb.DuckDBPyConnection, pairs: set[tuple[str, str | None]], before_day: int
) -> dict[tuple[str, str], int]:
    """Distinct earlier days (< ``before_day``) on which each (user, dst_host) pair occurs."""
    known = sorted(p for p in pairs if p[0] is not None and p[1] is not None)
    if not known:
        return {}
    cutoff = EPOCH + timedelta(days=before_day)
    rows = con.execute(
        'SELECT "user", dst_host, count(DISTINCT floor(epoch(timestamp) / 86400)) '
        'FROM events WHERE timestamp < ? AND "user" IN (SELECT unnest(?)) '
        "AND dst_host IN (SELECT unnest(?)) GROUP BY 1, 2",
        [cutoff, sorted({u for u, _ in known}), sorted({h for _, h in known})],
    ).fetchall()
    days = {(u, h): int(n) for u, h, n in rows}
    return {p: days.get(p, 0) for p in known}


def is_known_admin(con: duckdb.DuckDBPyConnection, info: dict, min_days: int) -> bool:
    """Every pair has a destination host and was seen on >= ``min_days`` earlier days."""
    pairs = incident_pairs(con, info)
    if not pairs or any(u is None or h is None for u, h in pairs):
        return False
    hist = pair_history_days(con, pairs, day_of(info["start"]))
    return all(hist.get(p, 0) >= min_days for p in pairs)


def seconds_on(n_events: int, has_summary: bool, cfg: FeedbackConfig) -> float:
    t = cfg.time_base_s + cfg.time_per_event_s * min(n_events, cfg.time_max_events)
    return t * (cfg.time_summary_factor if has_summary else 1.0)


def decide_one(
    row: VerdictRow,
    redteam: bool,
    known_admin: bool,
    n_events: int,
    cfg: FeedbackConfig,
    decided_at: datetime,
) -> AnalystDecision:
    """The simulated analyst's decision on one agent verdict."""
    agent = row.verdict if row.status == "ok" else None
    if redteam:
        final, reason = "malicious", (None if agent == "malicious" else MISSED)
    else:
        final, reason = "benign", (KNOWN_ADMIN if known_admin else NOISE)
    action = "approve" if agent == final else "override"
    secs = seconds_on(n_events, row.status == "ok", cfg)
    decided_at = decided_at.replace(tzinfo=None)
    return AnalystDecision(
        decision_id="D-sim-" + hashlib.sha256(row.verdict_id.encode()).hexdigest()[:12],
        incident_id=row.incident_id,
        verdict_id=row.verdict_id,
        run_id=row.run_id,
        source=row.source,
        analyst=SIMULATED_ANALYST,
        action=action,
        agent_verdict=agent,
        agent_confidence=row.confidence if agent else None,
        final_verdict=final,
        reason_code=reason,
        note=None,
        would_auto_close=row.would_auto_close,
        audit_sample=row.audit_sample,
        opened_at=decided_at - timedelta(seconds=secs),
        decided_at=decided_at,
        seconds_on_alert=secs,
        model=row.model,
        prompt_version=row.prompt_version,
        policy_version=POLICY_VERSION,
        is_simulated=True,
    )


def simulate(
    con: duckdb.DuckDBPyConnection,
    rows: list[VerdictRow],
    cfg: FeedbackConfig,
    decided_at: datetime,
    write: bool = True,
) -> list[AnalystDecision]:
    """Decide every row; with ``write``, append the decisions (idempotent per verdict)."""
    ids = [r.incident_id for r in rows]
    truth = incident_truth(con, ids)
    info = incident_info(con, ids)
    out = []
    for r in rows:
        red = truth.get(r.incident_id, False)
        known = not red and is_known_admin(con, info[r.incident_id], cfg.known_admin_min_days)
        out.append(decide_one(r, red, known, int(info[r.incident_id]["n_events"]), cfg, decided_at))
    if write:
        ensure_decisions(con)
        have = {
            d
            for (d,) in con.execute(
                "SELECT decision_id FROM decisions WHERE decision_id IN (SELECT unnest(?))",
                [[d.decision_id for d in out]],
            ).fetchall()
        }
        for d in out:
            if d.decision_id not in have:
                insert_decision(con, d)
    return out
