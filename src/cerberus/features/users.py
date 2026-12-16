"""Resolve the acting user of events that carry none.

Most Sysmon event types (registry, image load, process access) in the OTRF data have no
``User`` field, but they do name the process behind them by GUID. Sysmon events that do
carry a user (process create, network connect) give a GUID -> user map, scoped to one
dataset and host because GUIDs are only unique per machine. Only ``events`` is read; the
result is the temp view ``events_resolved``: the events columns, with ``user`` filled in
where possible, plus ``user_origin``: 'event', 'process_guid' or null.
"""

from __future__ import annotations

import duckdb

GUID_FIELDS = ("ProcessGuid", "SourceProcessGUID", "SourceProcessGuid")

_GUID_EXPR = (
    "CASE WHEN source = 'otrf' THEN lower(coalesce("
    + ", ".join(f"json_extract_string(raw, '$.{f}')" for f in GUID_FIELDS)
    + ")) END"
)

RESOLVE_SQL = f"""
CREATE OR REPLACE TEMP VIEW events_resolved AS
WITH g AS (
    SELECT *, {_GUID_EXPR} AS process_guid FROM events
),
guid_user AS (
    -- the most common user seen for a process GUID on one host in one dataset
    SELECT dataset_id, dst_host, process_guid, mode(user) AS guid_user
    FROM g
    WHERE user IS NOT NULL AND process_guid IS NOT NULL
    GROUP BY dataset_id, dst_host, process_guid
)
SELECT
    g.* EXCLUDE (process_guid) REPLACE (coalesce(g.user, m.guid_user) AS user),
    CASE WHEN g.user IS NOT NULL THEN 'event'
         WHEN m.guid_user IS NOT NULL THEN 'process_guid' END AS user_origin
FROM g
LEFT JOIN guid_user m
    ON  m.dataset_id = g.dataset_id AND m.dst_host = g.dst_host
    AND m.process_guid = g.process_guid
"""


def resolve_users(con: duckdb.DuckDBPyConnection) -> None:
    """Create the ``events_resolved`` view over ``events``."""
    con.execute(RESOLVE_SQL)


def resolution_counts(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, int]]:
    """Events per source by where their user came from ('event', 'process_guid', 'none')."""
    rows = con.execute(
        "SELECT source, coalesce(user_origin, 'none'), count(*) FROM events_resolved "
        "GROUP BY ALL ORDER BY ALL"
    ).fetchall()
    out: dict[str, dict[str, int]] = {}
    for source, origin, n in rows:
        out.setdefault(source, {})[origin] = n
    return out
