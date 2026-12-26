"""Read-only tools the triage agent can call, over label-free DuckDB views.

The tools query only ``agent_events`` and ``agent_windows``. Those views leave out labels,
ATT&CK technique columns, and every ID that embeds the OTRF dataset name (event IDs,
window IDs, ``dataset_id``, ``source``). Events reach the model as short refs (E1, E2, ...)
that only the harness can map back to real event IDs.

Every result is compact JSON with a hard byte cap, wrapped as untrusted data.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import duckdb
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from cerberus.agent.attack import AttackIndex
from cerberus.agent.sanitize import clean, data_block

# Columns the agent may see. Everything else (labels, technique_ids, n_labeled,
# dataset_id, source, window_id, event_ids) stays out of the views.
AGENT_EVENT_COLUMNS = (
    "event_id",  # used inside the tools to join; never returned to the model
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
    "raw",
)
AGENT_WINDOW_COLUMNS = (
    "user",
    "window_start",
    "window_end",
    "n_events",
    "n_dst_hosts",
    "n_src_hosts",
    "n_failure",
    "n_new_dst_hosts",
    "anomaly_score",
    "top_features",
)
FORBIDDEN_COLUMNS = frozenset(
    {"label", "technique_ids", "n_labeled", "dataset_id", "source", "window_id", "event_ids"}
)

# Raw Windows fields worth showing; everything else in ``raw`` (lab tags, collector
# metadata, the full Message text) is left out.
RAW_WHITELIST = (
    "ParentImage",
    "ParentCommandLine",
    "ParentProcessName",
    "SourceImage",
    "TargetImage",
    "GrantedAccess",
    "CallTrace",
    "TargetObject",
    "Details",
    "TargetFilename",
    "ImageLoaded",
    "Signed",
    "ServiceName",
    "TaskName",
    "ObjectName",
    "AccessMask",
    "ShareName",
    "RelativeTargetName",
    "PipeName",
    "QueryName",
    "DestinationIp",
    "DestinationPort",
    "DestinationHostname",
    "SourceIp",
    "IpAddress",
    "TargetUserName",
    "SubjectUserName",
    "PrivilegeList",
)

LIMITS = {
    "get_user_history": {"rows": 24, "bytes": 4000},
    "get_related_events": {"rows": 20, "bytes": 8000},
    "get_host_activity": {"rows": 15, "bytes": 3000},
    "lookup_attack_technique": {"rows": 5, "bytes": 3000},
}
FIELD_CAPS = {"process": 160, "command_line": 300, "raw": 200, "other": 120}
MAX_HISTORY_DAYS = 30
MAX_HOST_SPAN = timedelta(hours=24)


def create_agent_views(con: duckdb.DuckDBPyConnection) -> None:
    """Create the label-free ``agent_events`` / ``agent_windows`` temp views.

    Needs ``events_resolved`` (cerberus.features.users.resolve_users) and ``windows``.
    """
    ev = ", ".join(f'"{c}"' for c in AGENT_EVENT_COLUMNS)
    win = ", ".join(f'"{c}"' for c in AGENT_WINDOW_COLUMNS)
    con.execute(f"CREATE OR REPLACE TEMP VIEW agent_events AS SELECT {ev} FROM events_resolved")
    con.execute(f"CREATE OR REPLACE TEMP VIEW agent_windows AS SELECT {win} FROM windows")


class RefMap:
    """Short per-incident event refs (E1, E2, ...) and the refs the model has been shown."""

    def __init__(self) -> None:
        self._ref: dict[str, str] = {}
        self._event: dict[str, str] = {}
        self.shown: set[str] = set()

    def ref(self, event_id: str) -> str:
        if event_id not in self._ref:
            r = f"E{len(self._ref) + 1}"
            self._ref[event_id], self._event[r] = r, event_id
        return self._ref[event_id]

    def show(self, event_id: str) -> str:
        r = self.ref(event_id)
        self.shown.add(r)
        return r

    def event_id(self, ref: str) -> str | None:
        return self._event.get(ref.strip().upper())


@dataclass
class ToolContext:
    con: duckdb.DuckDBPyConnection
    attack: AttackIndex
    event_ids: list[str]  # the incident's events (harness side only)
    start: datetime
    end: datetime
    refs: RefMap = field(default_factory=RefMap)


# ---------------------------------------------------------------- tool inputs

_EMPTY = ("", "[]", "null", "none")


def list_from_string(v: object) -> object:
    """Small local models often send arrays as JSON or Python list text ("['E1', 'E2']").

    Decode such strings to lists; anything else is left for normal validation.
    """
    if not isinstance(v, str):
        return v
    text = v.strip()
    if text.lower() in _EMPTY:
        return []
    for parse in (json.loads, ast.literal_eval):
        try:
            out = parse(text)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
        if isinstance(out, (list, tuple)):
            return list(out)
    return [text] if "," not in text else [t.strip() for t in text.split(",") if t.strip()]


def none_from_empty(v: object) -> object:
    return None if isinstance(v, str) and v.strip().lower() in _EMPTY else v


StrList = Annotated[list[str], BeforeValidator(list_from_string)]


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @field_validator("*", mode="after")
    @classmethod
    def _naive_utc(cls, v: object) -> object:
        """Stored timestamps are naive UTC; convert aware input times to match."""
        if isinstance(v, datetime) and v.tzinfo is not None:
            return v.astimezone(UTC).replace(tzinfo=None)
        return v


class UserHistoryInput(_Input):
    user: str = Field(min_length=1, max_length=200)
    before: datetime | None = None
    days: int = Field(default=7, ge=1, le=MAX_HISTORY_DAYS)


class RelatedEventsInput(_Input):
    event_refs: StrList = Field(default=[], max_length=20)
    event_type: Annotated[str | None, BeforeValidator(none_from_empty)] = Field(
        default=None, max_length=100
    )
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=20, ge=1, le=20)


class HostActivityInput(_Input):
    host: str = Field(min_length=1, max_length=200)
    start: datetime | None = None
    end: datetime | None = None


class AttackLookupInput(_Input):
    query: str = Field(min_length=1, max_length=100)


# ---------------------------------------------------------------- helpers


def _iso(ts: object) -> str | None:
    return ts.isoformat(timespec="seconds") if isinstance(ts, datetime) else None


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list) -> list[dict]:
    rel = con.execute(sql, params)
    cols = [d[0] for d in rel.description]
    return [dict(zip(cols, r, strict=True)) for r in rel.fetchall()]


def _fit(payload: dict, list_key: str, max_bytes: int) -> tuple[dict, bool]:
    """Drop rows from the end of ``payload[list_key]`` until the JSON fits ``max_bytes``."""
    truncated = False
    while len(json.dumps(payload, default=str)) > max_bytes and payload.get(list_key):
        payload[list_key].pop()
        truncated = True
    if len(json.dumps(payload, default=str)) > max_bytes:
        return {"error": "result too large"}, True
    return payload, truncated


def _raw_fields(raw: object) -> dict[str, str]:
    if not raw:
        return {}
    try:
        doc = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except (ValueError, TypeError):
        return {}
    if not isinstance(doc, dict):
        return {}
    return {
        k: clean(doc[k], FIELD_CAPS["raw"]) for k in RAW_WHITELIST if doc.get(k) not in (None, "")
    }


def mark_shown(payload: object, refs: RefMap) -> None:
    """Record every event ref that appears in ``payload`` as shown to the model."""
    if isinstance(payload, dict):
        r = payload.get("ref")
        if isinstance(r, str) and refs.event_id(r) is not None:
            refs.shown.add(r)
        for v in payload.values():
            mark_shown(v, refs)
    elif isinstance(payload, list):
        for v in payload:
            mark_shown(v, refs)


def event_view(row: dict, refs: RefMap) -> dict:
    """One event as the model sees it: a ref instead of the ID, cleaned fields, no Nones."""
    out = {
        "ref": refs.ref(row["event_id"]),
        "time": _iso(row["timestamp"]),
        "type": clean(row.get("event_type"), FIELD_CAPS["other"]),
        "user": clean(row.get("user"), FIELD_CAPS["other"]),
        "src": clean(row.get("src_host"), FIELD_CAPS["other"]),
        "dst": clean(row.get("dst_host"), FIELD_CAPS["other"]),
        "logon_type": clean(row.get("logon_type"), FIELD_CAPS["other"]),
        "auth": clean(row.get("auth_type"), FIELD_CAPS["other"]),
        "outcome": clean(row.get("outcome"), FIELD_CAPS["other"]),
        "process": clean(row.get("process"), FIELD_CAPS["process"]),
        "cmd": clean(row.get("command_line"), FIELD_CAPS["command_line"]),
        "fields": _raw_fields(row.get("raw")) or None,
    }
    return {k: v for k, v in out.items() if v is not None}


def fetch_events(
    ctx: ToolContext,
    event_ids: list[str] | None = None,
    event_type: str | None = None,
    offset: int = 0,
    limit: int = 20,
) -> tuple[list[dict], int]:
    """The incident's events (or a subset), ordered by time, and how many matched."""
    ids = ctx.event_ids if event_ids is None else event_ids
    if not ids:
        return [], 0
    # The incident span holds all its events; it lets DuckDB skip Parquet row groups.
    where = "timestamp BETWEEN ? AND ? AND event_id IN (SELECT unnest(?))"
    params: list = [ctx.start, ctx.end, ids]
    if event_type:
        where += " AND event_type = ?"
        params.append(event_type)
    total = _rows(ctx.con, f"SELECT count(*) AS n FROM agent_events WHERE {where}", params)[0]["n"]
    rows = _rows(
        ctx.con,
        f"SELECT * FROM agent_events WHERE {where} ORDER BY timestamp, event_id LIMIT ? OFFSET ?",
        [*params, limit, offset],
    )
    return rows, int(total)


# ---------------------------------------------------------------- tools


def get_user_history(ctx: ToolContext, args: UserHistoryInput) -> dict:
    before = args.before or ctx.start
    since = before - timedelta(days=args.days)
    lim = LIMITS["get_user_history"]["rows"]
    windows = _rows(
        ctx.con,
        "SELECT * FROM agent_windows WHERE user = ? AND window_start >= ? AND window_end <= ? "
        "ORDER BY window_start DESC",
        [args.user, since, before],
    )
    hosts = _rows(
        ctx.con,
        "SELECT dst_host AS host, count(*) AS n FROM agent_events "
        "WHERE user = ? AND timestamp >= ? AND timestamp < ? AND dst_host IS NOT NULL "
        "GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5",
        [args.user, since, before],
    )
    hours = _rows(
        ctx.con,
        "SELECT hour(timestamp) AS h, count(*) AS n FROM agent_events "
        "WHERE user = ? AND timestamp >= ? AND timestamp < ? GROUP BY 1",
        [args.user, since, before],
    )
    by_hour = [0] * 24
    for r in hours:
        by_hour[int(r["h"])] = int(r["n"])
    return {
        "user": clean(args.user, FIELD_CAPS["other"]),
        "from": _iso(since),
        "to": _iso(before),
        "n_windows": len(windows),
        "n_events": int(sum(w["n_events"] for w in windows)),
        "usual_dst_hosts": [{"host": clean(h["host"]), "n": int(h["n"])} for h in hosts],
        "events_by_hour": by_hour,
        "windows": [
            {
                "start": _iso(w["window_start"]),
                "events": int(w["n_events"]),
                "dst_hosts": int(w["n_dst_hosts"]),
                "failures": int(w["n_failure"]),
                "new_dst_hosts": int(w["n_new_dst_hosts"]),
                "anomaly": None if w["anomaly_score"] is None else round(w["anomaly_score"], 3),
                "top_features": list(w["top_features"] or []),
            }
            for w in windows[:lim]
        ],
    }


def get_related_events(ctx: ToolContext, args: RelatedEventsInput) -> dict:
    ids = None
    unknown = []
    if args.event_refs:
        ids = []
        for r in args.event_refs:
            eid = ctx.refs.event_id(r)
            if eid is None or eid not in ctx.event_ids:
                unknown.append(r)
            else:
                ids.append(eid)
    rows, total = fetch_events(ctx, ids, args.event_type, args.offset, args.limit)
    out = {
        "total": total,
        "offset": args.offset,
        "events": [event_view(r, ctx.refs) for r in rows],
    }
    if args.offset + len(rows) < total:
        out["next_offset"] = args.offset + len(rows)
    if unknown:
        out["unknown_refs"] = unknown[:20]
    return out


def get_host_activity(ctx: ToolContext, args: HostActivityInput) -> dict:
    start = args.start or ctx.start
    end = args.end or ctx.end
    if end <= start:
        raise ValueError("end must be after start")
    end = min(end, start + MAX_HOST_SPAN)
    lim = LIMITS["get_host_activity"]["rows"]
    users = _rows(
        ctx.con,
        "SELECT user, count(*) AS n, count(*) FILTER (WHERE outcome = 'failure') AS failures, "
        "list(event_type ORDER BY event_type) AS types FROM agent_events "
        "WHERE (dst_host = ? OR src_host = ?) AND timestamp >= ? AND timestamp < ? "
        "AND user IS NOT NULL GROUP BY user ORDER BY n DESC, user",
        [args.host, args.host, start, end],
    )

    def top_types(types: list[str]) -> list[str]:
        counts: dict[str, int] = {}
        for t in types:
            counts[t] = counts.get(t, 0) + 1
        return [clean(t) for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]]

    return {
        "host": clean(args.host, FIELD_CAPS["other"]),
        "from": _iso(start),
        "to": _iso(end),
        "n_users": len(users),
        "users": [
            {
                "user": clean(u["user"], FIELD_CAPS["other"]),
                "events": int(u["n"]),
                "failures": int(u["failures"]),
                "top_event_types": top_types(u["types"]),
            }
            for u in users[:lim]
        ],
    }


def lookup_attack_technique(ctx: ToolContext, args: AttackLookupInput) -> dict:
    hits = ctx.attack.lookup(args.query, limit=LIMITS["lookup_attack_technique"]["rows"])
    desc_len = 400 if len(hits) == 1 else 200
    return {
        "query": clean(args.query, 100),
        "techniques": [
            {
                "id": t.id,
                "name": t.name,
                "tactics": list(t.tactics),
                **({"parent": t.parent} if t.is_subtechnique else {}),
                "description": t.description[:desc_len],
            }
            for t in hits
        ],
    }


Tool = tuple[type[_Input], Callable[[ToolContext, Any], dict], str, str]
TOOLS: dict[str, Tool] = {
    "get_user_history": (
        UserHistoryInput,
        get_user_history,
        "windows",
        "A user's past activity before a time: hourly windows with anomaly scores, the "
        "hosts they usually reach, and events by hour of day. Use it to judge whether the "
        "incident is normal for this user.",
    ),
    "get_related_events": (
        RelatedEventsInput,
        get_related_events,
        "events",
        "The raw events behind this incident, oldest first, at most 20 per call. Page with "
        "offset, filter by event_type, or fetch specific refs.",
    ),
    "get_host_activity": (
        HostActivityInput,
        get_host_activity,
        "users",
        "Which users were active on a host (as source or destination) in a time range "
        "(default: the incident's time range, at most 24 hours).",
    ),
    "lookup_attack_technique": (
        AttackLookupInput,
        lookup_attack_technique,
        "techniques",
        "Look up MITRE ATT&CK Enterprise techniques by ID (e.g. T1003.001) or keyword. "
        "Use it to confirm a technique ID before you cite it.",
    ),
}

_PROPS: dict[str, dict] = {
    "get_user_history": {
        "properties": {
            "user": {"type": "string", "description": "Account name as shown in the events."},
            "before": {
                "type": "string",
                "description": "ISO time; history ends here (default: incident start).",
            },
            "days": {"type": "integer", "description": "Days of history, 1-30 (default 7)."},
        },
        "required": ["user"],
    },
    "get_related_events": {
        "properties": {
            "event_refs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Specific event refs such as E3 (optional).",
            },
            "event_type": {
                "type": "string",
                "description": "Only this event type, e.g. Sysmon:1 (optional).",
            },
            "offset": {"type": "integer", "description": "Skip this many events (default 0)."},
            "limit": {"type": "integer", "description": "At most this many, 1-20 (default 20)."},
        },
        "required": [],
    },
    "get_host_activity": {
        "properties": {
            "host": {"type": "string", "description": "Host name as shown in the events."},
            "start": {"type": "string", "description": "ISO start time (optional)."},
            "end": {"type": "string", "description": "ISO end time (optional)."},
        },
        "required": ["host"],
    },
    "lookup_attack_technique": {
        "properties": {
            "query": {"type": "string", "description": "Technique ID or a keyword."},
        },
        "required": ["query"],
    },
}


def tool_specs() -> list[dict]:
    """The read-only tools as Anthropic tool definitions (fixed order, for caching)."""
    return [
        {
            "name": name,
            "description": desc,
            "input_schema": {"type": "object", "additionalProperties": False, **_PROPS[name]},
        }
        for name, (_, _, _, desc) in TOOLS.items()
    ]


def run_tool(ctx: ToolContext, name: str, raw_input: object) -> tuple[str, bool]:
    """Run one tool call. Returns (tool_result text, is_error). Never raises on bad input."""
    if name not in TOOLS:
        return f"Unknown tool {name!r}. Available: {', '.join(TOOLS)}, submit_verdict.", True
    model, fn, list_key, _ = TOOLS[name]
    try:
        args = model.model_validate(raw_input if isinstance(raw_input, dict) else {})
    except ValidationError as e:
        msgs = "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        return f"Invalid input for {name}: {msgs}", True
    try:
        payload = fn(ctx, args)
    except (ValueError, duckdb.Error) as e:
        return f"{name} failed: {clean(e, 200)}", True
    lim = LIMITS[name]
    payload, truncated = _fit(payload, list_key, lim["bytes"])
    mark_shown(payload, ctx.refs)  # only refs that survived the cap count as shown
    return data_block({"tool": name, "result": payload, "truncated": truncated}), False
