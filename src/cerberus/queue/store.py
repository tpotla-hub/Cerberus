"""The analyst queue's data layer: what is queued, the evidence, and the decision log.

Plain functions over DuckDB, no Streamlit, so they can be tested directly.

What the analyst sees is deliberately limited:

* no ground truth (``label``, ``technique_ids``, ``n_labeled``) and no ``dataset_id`` or
  ``source``: an OTRF dataset ID names the attack and would bias the decision;
* no ``would_auto_close`` / ``audit_sample``, and no policy reasons (which include
  ``shadow_mode`` / ``audit_sample`` and so reveal the same thing). They are stored with
  each decision for evaluation, never shown.

The ``decisions`` table is append-only: rows are never updated or deleted. Deciding an
incident again adds a row; ``current_decisions`` holds the latest *human* row per
incident. Rows from the simulated analyst (``is_simulated``, analyst ``simulated``) live
in the same table but only ever appear in ``simulated_decisions``: they can never
replace a person's decision, nor take an incident out of the queue.
"""

from __future__ import annotations

import getpass
import os
import uuid
from datetime import UTC, datetime

import duckdb
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cerberus.agent.tools import create_agent_views
from cerberus.config import Settings
from cerberus.db import create_events_view, ensure_table, table_columns
from cerberus.features.users import resolve_users
from cerberus.policy.autoclose import POLICY_VERSION, QUEUE
from cerberus.schema import insert_sql

ACTIONS = ("approve", "override", "escalate")
VERDICTS = ("benign", "suspicious", "malicious")
REASON_CODES = (
    "known_admin_task",
    "missed_lateral_movement",
    "wrong_technique",
    "insufficient_evidence",
    "false_positive_noise",
    "other",
)
NOTE_MAX = 2000
SIMULATED_ANALYST = "simulated"
ANALYST_ENV = "CERBERUS_ANALYST"
EVENT_LIMIT = 200  # other (non-cited) events shown per incident

# Columns of a queue row. Hidden on purpose: dataset_id, source, would_auto_close,
# audit_sample, policy_reasons (see the module docstring).
QUEUE_COLUMNS = (
    "incident_id",
    "verdict_id",
    "user",
    "start",
    "end",
    "n_events",
    "max_anomaly_score",
    "status",
    "verdict",
    "confidence",
    "attack_techniques",
    "reasoning",
    "cited_event_ids",
    "risk_signals",
    "model",
    "prompt_version",
    "decided_action",
)
EVENT_COLUMNS = (
    "event_id",
    "timestamp",
    "user",
    "src_host",
    "dst_host",
    "event_type",
    "logon_type",
    "auth_type",
    "outcome",
    "process",
    "command_line",
)


class AnalystDecision(BaseModel):
    """One row of ``decisions``: an analyst's action on one agent verdict."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    incident_id: str
    verdict_id: str
    run_id: str
    source: str  # stored for analysis; never shown in the UI
    analyst: str
    action: str  # approve | override | escalate
    agent_verdict: str | None
    agent_confidence: float | None
    final_verdict: str | None  # benign | suspicious | malicious; empty for escalate
    reason_code: str | None
    note: str | None = Field(default=None, max_length=NOTE_MAX)
    would_auto_close: bool  # stored, never shown (would bias the analyst)
    audit_sample: bool  # stored, never shown
    opened_at: datetime
    decided_at: datetime
    seconds_on_alert: float = Field(ge=0)
    model: str
    prompt_version: str
    policy_version: str
    is_simulated: bool = False  # last column: added to existing tables in place

    @model_validator(mode="after")
    def _rules(self) -> AnalystDecision:
        if self.is_simulated != (self.analyst == SIMULATED_ANALYST):
            raise ValueError(f"is_simulated is set exactly when analyst is {SIMULATED_ANALYST!r}")
        if self.action not in ACTIONS:
            raise ValueError(f"unknown action {self.action!r}")
        if self.final_verdict is not None and self.final_verdict not in VERDICTS:
            raise ValueError(f"unknown verdict {self.final_verdict!r}")
        if self.reason_code is not None and self.reason_code not in REASON_CODES:
            raise ValueError(f"unknown reason_code {self.reason_code!r}")
        if self.action == "approve":
            if self.agent_verdict is None:
                raise ValueError("nothing to approve: the agent gave no verdict; override it")
            if self.final_verdict != self.agent_verdict:
                raise ValueError("approve keeps the agent's verdict")
        elif self.action == "override":
            if self.final_verdict is None or self.final_verdict == self.agent_verdict:
                raise ValueError("override needs a verdict different from the agent's")
            if self.reason_code is None:
                raise ValueError("override needs a reason code")
        elif self.final_verdict is not None:
            raise ValueError("escalate leaves the final verdict empty")
        return self


def ensure_decisions(con: duckdb.DuckDBPyConnection) -> None:
    """Create ``decisions`` and its views. A table from before ``is_simulated`` existed
    gets the column added in place (default false), so no existing row is lost or changed
    in any other way."""
    cols = list(AnalystDecision.model_fields)
    if table_columns(con, "decisions") == cols[:-1] and cols[-1] == "is_simulated":
        con.execute("ALTER TABLE decisions ADD COLUMN is_simulated BOOLEAN NOT NULL DEFAULT false")
    ensure_table(con, AnalystDecision, "decisions", "decision_id")
    latest = (
        "QUALIFY row_number() OVER (PARTITION BY incident_id "
        "ORDER BY decided_at DESC, decision_id DESC) = 1"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW current_decisions AS SELECT * FROM decisions "
        f"WHERE NOT is_simulated {latest}"
    )
    con.execute(
        f"CREATE OR REPLACE VIEW simulated_decisions AS SELECT * FROM decisions "
        f"WHERE is_simulated {latest}"
    )


def insert_decision(con: duckdb.DuckDBPyConnection, row: AnalystDecision) -> None:
    ensure_decisions(con)
    data = row.model_dump()
    con.execute(
        insert_sql(AnalystDecision, "decisions"),
        [data[c] for c in AnalystDecision.model_fields],
    )


def connect(settings: Settings, source: str | None = None) -> duckdb.DuckDBPyConnection:
    """Open the database; with ``source``, also create that source's label-free event views.

    Callers should close the connection soon: DuckDB lets only one process write at a time,
    so a long-lived connection would block the scoring and agent scripts.
    """
    con = duckdb.connect(str(settings.paths.database))
    if source is not None:
        dirs = {"lanl": settings.paths.processed_lanl, "otrf": settings.paths.processed_otrf}
        create_events_view(con, [dirs[source]])
        resolve_users(con)
        create_agent_views(con)
    return con


def incident_source(con: duckdb.DuckDBPyConnection, incident_id: str) -> str | None:
    """The incident's source, used to pick its event files (never shown to the analyst)."""
    rows = con.execute(
        "SELECT source FROM incidents WHERE incident_id = ?", [incident_id]
    ).fetchall()
    return rows[0][0] if rows else None


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list | None = None) -> list[dict]:
    rel = con.execute(sql, params or [])
    cols = [d[0] for d in rel.description]
    return [dict(zip(cols, r, strict=True)) for r in rel.fetchall()]


_LATEST_QUEUED = f"""
    SELECT * FROM (
        SELECT * FROM verdicts WHERE NOT eval_only
        QUALIFY row_number() OVER (
            PARTITION BY incident_id ORDER BY created_at DESC, run_id DESC
        ) = 1
    ) WHERE policy_action = '{QUEUE}'
"""


def load_queue(con: duckdb.DuckDBPyConnection, include_decided: bool = False) -> list[dict]:
    """Queued incidents (latest verdict per incident), riskiest first.

    Order: incidents with a risk signal first, then the highest anomaly score, then the
    verdict (malicious, suspicious or no valid verdict, benign), then the incident ID.
    """
    ensure_decisions(con)
    cols = ", ".join(
        {
            "user": "v.user",
            "start": "i.start",
            "end": 'i."end"',
            "n_events": "i.n_events",
            "max_anomaly_score": "i.max_anomaly_score",
            "decided_action": "d.action AS decided_action",
        }.get(c, f"v.{c}")
        for c in QUEUE_COLUMNS
    )
    where = "" if include_decided else "WHERE d.incident_id IS NULL"
    return _rows(
        con,
        f"""
        SELECT {cols} FROM ({_LATEST_QUEUED}) v
        LEFT JOIN incidents i USING (incident_id)
        LEFT JOIN current_decisions d USING (incident_id)
        {where}
        ORDER BY len(v.risk_signals) > 0 DESC, i.max_anomaly_score DESC NULLS LAST,
            CASE v.verdict WHEN 'malicious' THEN 0 WHEN 'benign' THEN 2 ELSE 1 END,
            v.incident_id
        """,
    )


def queue_item(con: duckdb.DuckDBPyConnection, incident_id: str) -> dict | None:
    rows = [r for r in load_queue(con, include_decided=True) if r["incident_id"] == incident_id]
    return rows[0] if rows else None


def load_events(
    con: duckdb.DuckDBPyConnection, item: dict, limit: int = EVENT_LIMIT
) -> tuple[list[dict], list[dict], int]:
    """(cited events, other events up to ``limit``, total events) for a queue item.

    Reads the label-free ``agent_events`` view (create it with create_agent_views).
    """
    inc = con.execute(
        'SELECT event_ids, start, "end" FROM incidents WHERE incident_id = ?',
        [item["incident_id"]],
    ).fetchall()
    if not inc:
        return [], [], 0
    all_ids, start, end = list(inc[0][0]), inc[0][1], inc[0][2]
    # The time range lets DuckDB skip Parquet row groups; the IDs pick the exact events.
    span = "timestamp BETWEEN ? AND ? AND event_id IN (SELECT unnest(?))"
    cited = list(item["cited_event_ids"] or [])
    cols = ", ".join(f'"{c}"' for c in EVENT_COLUMNS)
    cited_rows = _rows(
        con,
        f"SELECT {cols} FROM agent_events WHERE {span} ORDER BY timestamp, event_id",
        [start, end, cited],
    )
    other = [e for e in all_ids if e not in set(cited)]
    other_rows = _rows(
        con,
        f"SELECT {cols} FROM agent_events WHERE {span} ORDER BY timestamp, event_id LIMIT ?",
        [start, end, other, limit],
    )
    return cited_rows, other_rows, len(all_ids)


def top_window_features(con: duckdb.DuckDBPyConnection, incident_id: str) -> dict:
    """Label-free features of the incident's highest-scoring window."""
    rows = _rows(
        con,
        "SELECT w.* EXCLUDE (n_labeled, technique_ids, dataset_id, source, window_id, "
        "event_ids, split) FROM windows w JOIN alerts a USING (window_id) "
        "WHERE a.incident_id = ? ORDER BY w.anomaly_score DESC, w.window_start LIMIT 1",
        [incident_id],
    )
    return rows[0] if rows else {}


def default_analyst(env: dict | None = None) -> str:
    env = os.environ if env is None else env
    return env.get(ANALYST_ENV) or getpass.getuser() or "analyst"


def record_decision(
    con: duckdb.DuckDBPyConnection,
    incident_id: str,
    action: str,
    opened_at: datetime,
    final_verdict: str | None = None,
    reason_code: str | None = None,
    note: str | None = None,
    analyst: str | None = None,
    now: datetime | None = None,
) -> AnalystDecision:
    """Validate and append one decision on the incident's latest queued verdict."""
    ensure_decisions(con)
    v = _rows(con, f"SELECT * FROM ({_LATEST_QUEUED}) WHERE incident_id = ?", [incident_id])
    if not v:
        raise ValueError(f"{incident_id} is not in the queue")
    v = v[0]
    decided_at = now or datetime.now(UTC)
    analyst = analyst or default_analyst()
    if analyst == SIMULATED_ANALYST:
        raise ValueError("the simulated analyst writes through cerberus.feedback, not the queue")
    if action == "approve":
        final_verdict = v["verdict"]
    note = (note or "").strip() or None
    row = AnalystDecision(
        decision_id=f"D-{uuid.uuid4().hex[:12]}",
        incident_id=incident_id,
        verdict_id=v["verdict_id"],
        run_id=v["run_id"],
        source=v["source"],
        analyst=analyst,
        action=action,
        agent_verdict=v["verdict"],
        agent_confidence=v["confidence"],
        final_verdict=final_verdict,
        reason_code=reason_code or None,
        note=note,
        would_auto_close=v["would_auto_close"],
        audit_sample=v["audit_sample"],
        opened_at=_naive_utc(opened_at),
        decided_at=_naive_utc(decided_at),
        seconds_on_alert=max(0.0, (decided_at - opened_at).total_seconds()),
        model=v["model"],
        prompt_version=v["prompt_version"],
        policy_version=POLICY_VERSION,
    )
    insert_decision(con, row)
    return row


def _naive_utc(ts: datetime) -> datetime:
    """DuckDB TIMESTAMP has no zone: store UTC wall time."""
    return ts.astimezone(UTC).replace(tzinfo=None) if ts.tzinfo else ts
