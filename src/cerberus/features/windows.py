"""Per-user, per-window features, built from the normalized events only.

One row per (source, dataset_id, user, tumbling window). OTRF windows are also split by
dataset because each dataset is a separate simulation, even when two share a day.
LANL and OTRF go through the same SQL. Events with no user (after the process GUID
backfill) are left out.

Split, by window start:
  LANL: 'baseline' = the first ``baseline_days`` days of the slice. 'validation' runs
        through ``scoring.validation_end_day`` (inclusive) and 'test' is the rest; when
        it is unset, the post-baseline days split 50/50 by time.
  OTRF: 'all' (no benign period; everything is the fit set: approved 2026-12-16).

Rarity (rare processes, rare event types) is measured on the fit set: baseline-period
events (all events for OTRF), with red-team-labeled events left out.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import duckdb
import pandas as pd
from pydantic import BaseModel, ConfigDict

from cerberus.config import FeatureConfig
from cerberus.features.users import resolve_users

SECONDS_PER_DAY = 86_400
# Machine accounts: the account name (before '@') ends in '$', as in the LANL loader.
MACHINE_ACCOUNT_SQL = "split_part(user, '@', 1) LIKE '%$'"
FIT_ALL = datetime(9999, 1, 1)

# Feature name -> kind. 'count' features are log1p-scaled before modeling; 'ratio' are in [0, 1].
FEATURES: dict[str, str] = {
    "n_events": "count",
    "n_dst_hosts": "count",
    "n_src_hosts": "count",
    "n_event_types": "count",
    "n_success": "count",
    "n_failure": "count",
    "failure_ratio": "ratio",
    "n_logon_interactive": "count",
    "n_logon_remote_interactive": "count",
    "n_logon_network": "count",
    "n_logon_service_batch": "count",
    "n_logon_other": "count",
    "share_logon_interactive": "ratio",
    "share_logon_remote_interactive": "ratio",
    "share_logon_network": "ratio",
    "share_logon_service_batch": "ratio",
    "share_logon_other": "ratio",
    "off_hours_ratio": "ratio",
    "n_new_dst_hosts": "count",
    "n_new_src_hosts": "count",
    "new_dst_share": "ratio",
    "n_rare_processes": "count",
    "n_rare_event_types": "count",
}

# Share features added 2026-12-16 next to the volume features (which stay). Shares of a
# logon type are out of the window's events that have a logon type; new_dst_share is
# n_new_dst_hosts / n_dst_hosts. Each is 0 when its denominator is 0.
SHARE_FEATURES: tuple[str, ...] = (
    "share_logon_interactive",
    "share_logon_remote_interactive",
    "share_logon_network",
    "share_logon_service_batch",
    "share_logon_other",
    "new_dst_share",
)
# Feature sets compared on LANL validation; feature selection is decided there, not on OTRF.
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": tuple(FEATURES),
    "no_shares": tuple(f for f in FEATURES if f not in SHARE_FEATURES),
}

# Columns derived from labels: for evaluation only, never features or agent input.
WINDOW_LABEL_COLUMNS: tuple[str, ...] = ("n_labeled", "technique_ids")


class Window(BaseModel):
    """One user-window: features, the events behind it, labels and (later) scores."""

    model_config = ConfigDict(extra="forbid")

    window_id: str
    source: str
    dataset_id: str | None
    user: str
    window_start: datetime
    window_end: datetime
    split: str
    n_events: int
    n_dst_hosts: int
    n_src_hosts: int
    n_event_types: int
    n_success: int
    n_failure: int
    failure_ratio: float
    n_logon_interactive: int
    n_logon_remote_interactive: int
    n_logon_network: int
    n_logon_service_batch: int
    n_logon_other: int
    share_logon_interactive: float
    share_logon_remote_interactive: float
    share_logon_network: float
    share_logon_service_batch: float
    share_logon_other: float
    off_hours_ratio: float
    n_new_dst_hosts: int
    n_new_src_hosts: int
    new_dst_share: float
    n_rare_processes: int
    n_rare_event_types: int
    event_ids: list[str]
    n_labeled: int
    technique_ids: list[str]
    baseline_score: float | None = None
    baseline_pct: float | None = None
    baseline_source: str | None = None
    top_features: list[str] = []
    iforest_score: float | None = None
    iforest_pct: float | None = None
    anomaly_score: float | None = None


LOGON_CATEGORIES: dict[str, tuple[str, ...]] = {
    # LANL names and Windows numeric logon types mapped onto one set
    "interactive": ("Interactive", "2", "CachedInteractive", "11", "Unlock", "7"),
    "remote_interactive": ("RemoteInteractive", "10"),
    "network": ("Network", "3", "NetworkCleartext", "8"),
    "service_batch": ("Batch", "4", "Service", "5"),
}


def _logon_case() -> str:
    whens = " ".join(
        f"WHEN logon_type IN ({', '.join(repr(v) for v in values)}) THEN '{cat}'"
        for cat, values in LOGON_CATEGORIES.items()
    )
    return f"CASE {whens} WHEN logon_type IS NOT NULL THEN 'other' END"


def _off_hours_expr(cfg: FeatureConfig) -> str:
    start, end = cfg.off_hours_start, cfg.off_hours_end
    if start > end:  # wraps midnight, e.g. 19..7
        return f"(hour(timestamp) >= {start} OR hour(timestamp) < {end})"
    return f"(hour(timestamp) >= {start} AND hour(timestamp) < {end})"


def _machine_filter(cfg: FeatureConfig) -> str:
    return f" AND NOT ({MACHINE_ACCOUNT_SQL})" if cfg.drop_machine_accounts else ""


def _features_sql(cfg: FeatureConfig) -> str:
    ws_us = cfg.window_seconds * 1_000_000
    logon = {cat: f"count(*) FILTER (WHERE logon_cat = '{cat}')" for cat in LOGON_CATEGORIES}
    shares = ",\n    ".join(
        f"coalesce({col.replace('share_', 'n_')} / nullif(n_logon_typed, 0), 0.0) AS {col}"
        for col in SHARE_FEATURES
        if col.startswith("share_logon_")
    )
    return f"""
SELECT agg.* EXCLUDE (n_logon_typed),
    {shares},
    coalesce(n_new_dst_hosts / nullif(n_dst_hosts, 0), 0.0) AS new_dst_share
FROM (
WITH ev AS (
    SELECT *,
        make_timestamp((epoch_us(timestamp) // {ws_us}) * {ws_us}) AS window_start,
        timestamp < $fit_end AND NOT coalesce(label, false) AS in_fit
    FROM events_resolved
    WHERE source = $source AND user IS NOT NULL{_machine_filter(cfg)}
),
fit AS (SELECT * FROM ev WHERE in_fit),
proc_users AS (
    SELECT process, count(DISTINCT user) AS n_users FROM fit
    WHERE process IS NOT NULL GROUP BY process
),
type_share AS (
    SELECT event_type, count(*) / (SELECT count(*) FROM fit) AS share FROM fit
    WHERE event_type IS NOT NULL GROUP BY event_type
),
flagged AS (
    SELECT ev.*,
        dst_host IS NOT NULL AND row_number() OVER (
            PARTITION BY source, dataset_id, user, dst_host ORDER BY timestamp, event_id
        ) = 1 AS new_dst,
        src_host IS NOT NULL AND row_number() OVER (
            PARTITION BY source, dataset_id, user, src_host ORDER BY timestamp, event_id
        ) = 1 AS new_src,
        ev.process IS NOT NULL
            AND coalesce(pu.n_users, 0) <= {cfg.rare_process_max_users} AS rare_proc,
        ev.event_type IS NOT NULL
            AND coalesce(ts.share, 0) < {cfg.rare_event_type_share} AS rare_type,
        {_logon_case()} AS logon_cat,
        {_off_hours_expr(cfg)} AS off_hours
    FROM ev
    LEFT JOIN proc_users pu ON pu.process = ev.process
    LEFT JOIN type_share ts ON ts.event_type = ev.event_type
)
SELECT
    source, dataset_id, user, window_start,
    count(*)                                        AS n_events,
    count(DISTINCT dst_host)                        AS n_dst_hosts,
    count(DISTINCT src_host)                        AS n_src_hosts,
    count(DISTINCT event_type)                      AS n_event_types,
    count(*) FILTER (WHERE outcome = 'success')     AS n_success,
    count(*) FILTER (WHERE outcome = 'failure')     AS n_failure,
    coalesce(count(*) FILTER (WHERE outcome = 'failure')
        / nullif(count(*) FILTER (WHERE outcome IS NOT NULL), 0), 0.0) AS failure_ratio,
    {logon["interactive"]}                          AS n_logon_interactive,
    {logon["remote_interactive"]}                   AS n_logon_remote_interactive,
    {logon["network"]}                              AS n_logon_network,
    {logon["service_batch"]}                        AS n_logon_service_batch,
    count(*) FILTER (WHERE logon_cat = 'other')     AS n_logon_other,
    count(*) FILTER (WHERE logon_cat IS NOT NULL)   AS n_logon_typed,
    avg(off_hours::INT)                             AS off_hours_ratio,
    count(*) FILTER (WHERE new_dst)                 AS n_new_dst_hosts,
    count(*) FILTER (WHERE new_src)                 AS n_new_src_hosts,
    count(*) FILTER (WHERE rare_proc)               AS n_rare_processes,
    count(*) FILTER (WHERE rare_type)               AS n_rare_event_types,
    list(event_id ORDER BY timestamp, event_id)     AS event_ids,
    count(*) FILTER (WHERE label)                   AS n_labeled,
    list_sort(list_distinct(flatten(list(technique_ids)))) AS technique_ids
FROM flagged
GROUP BY source, dataset_id, user, window_start
) agg
ORDER BY source, dataset_id NULLS FIRST, user, window_start
"""


@dataclass(frozen=True)
class Periods:
    """Day boundaries of the LANL split (``None`` fields for OTRF: everything is 'all')."""

    fit_end: datetime
    baseline_end_day: int | None = None
    validation_end_day: int | None = None
    first_day: int | None = None
    last_day: int | None = None

    def split_of(self, window_start: datetime) -> str:
        if self.baseline_end_day is None:
            return "all"
        day = int((window_start - datetime(1970, 1, 1)).total_seconds()) // SECONDS_PER_DAY
        if day < self.baseline_end_day:
            return "baseline"
        return "validation" if day < self.validation_end_day else "test"


def periods_for(
    con: duckdb.DuckDBPyConnection,
    source: str,
    baseline_days: int,
    validation_end_day: int | None = None,
) -> Periods:
    """LANL: baseline = first ``baseline_days`` days; validation runs through
    ``validation_end_day`` (inclusive) and test is the rest. Without it, the
    post-baseline days split 50/50 by time."""
    if source != "lanl":
        return Periods(fit_end=FIT_ALL)
    first, last = con.execute(
        "SELECT min(epoch(timestamp))::BIGINT // 86400, max(epoch(timestamp))::BIGINT // 86400 "
        "FROM events WHERE source = 'lanl'"
    ).fetchall()[0]
    if first is None:
        raise ValueError("no LANL events")
    baseline_end = first + baseline_days
    post_days = last - baseline_end + 1
    if post_days < 2:
        raise ValueError(
            f"LANL slice has {post_days} day(s) after the {baseline_days}-day baseline; "
            "need at least 2 to split into validation and test"
        )
    if validation_end_day is None:
        test_start = baseline_end + post_days // 2
    else:
        test_start = validation_end_day + 1
        if not baseline_end < test_start <= last:
            raise ValueError(
                f"validation_end_day {validation_end_day} must leave at least one validation "
                f"day (from day {baseline_end}) and one test day (up to day {last})"
            )
    return Periods(
        fit_end=datetime(1970, 1, 1) + timedelta(days=baseline_end),
        baseline_end_day=baseline_end,
        validation_end_day=test_start,
        first_day=first,
        last_day=last,
    )


def machine_account_drop(
    con: duckdb.DuckDBPyConnection, source: str, cfg: FeatureConfig
) -> tuple[int, int]:
    """(events, windows) that dropping machine accounts removes; (0, 0) when it is off.

    Counts events with a resolved user (after the GUID backfill), so the numbers are
    what the windows lose.
    """
    if not cfg.drop_machine_accounts:
        return 0, 0
    resolve_users(con)
    ws_us = cfg.window_seconds * 1_000_000
    events, windows = con.execute(
        f"""
        SELECT count(*),
               count(DISTINCT (dataset_id, user, epoch_us(timestamp) // {ws_us}))
        FROM events_resolved
        WHERE source = $source AND user IS NOT NULL AND {MACHINE_ACCOUNT_SQL}
        """,
        {"source": source},
    ).fetchall()[0]
    return int(events), int(windows)


def build_windows(
    con: duckdb.DuckDBPyConnection, source: str, cfg: FeatureConfig, periods: Periods
) -> pd.DataFrame:
    """Compute the feature table for one source from the ``events`` view/table."""
    resolve_users(con)
    df = con.execute(_features_sql(cfg), {"source": source, "fit_end": periods.fit_end}).df()
    df["window_end"] = df["window_start"] + pd.Timedelta(seconds=cfg.window_seconds)
    df["split"] = [periods.split_of(ts.to_pydatetime()) for ts in df["window_start"]]
    epoch = (df["window_start"] - pd.Timestamp(0)) // pd.Timedelta(seconds=1)
    df["window_id"] = (
        df["source"] + ":" + df["dataset_id"].fillna("-") + ":" + df["user"] + ":"
        + epoch.astype(str)
    )  # fmt: skip
    for name, kind in FEATURES.items():
        df[name] = df[name].astype("float64" if kind == "ratio" else "int64")
    df["n_labeled"] = df["n_labeled"].astype("int64")
    df["dataset_id"] = df["dataset_id"].astype(object).where(df["dataset_id"].notna(), None)
    return df
