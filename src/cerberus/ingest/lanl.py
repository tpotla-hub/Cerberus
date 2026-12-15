"""Stream the LANL auth.txt.gz slice into Parquet in the events schema.

auth.txt.gz is about 7 GB compressed, so it is never loaded whole: it is read in Arrow
record batches, each batch is filtered and normalized, and the result is appended to one
Parquet file per day under ``<out_dir>/day=<n>/``. The data files are downloaded by hand;
this module never fetches anything.

What is kept:
  * only the continuous day range max(0, first red-team day - baseline_days) .. last
    red-team day (the file is time-sorted, so reading stops after it);
  * only events whose source user is a person account: machine accounts (name ends in
    "$") and missing users ("?") are dropped;
  * every user in the red-team file, plus a seeded, hash-based 5% sample of other users.

An auth event is labeled positive when (time, source user, source host, destination
host) equals a red-team row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from cerberus.config import load_settings
from cerberus.schema import conform, validate_rows

log = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
MISSING = "?"
AUTH_COLUMNS = (
    "time",
    "src_user",
    "dst_user",
    "src_host",
    "dst_host",
    "auth_type",
    "logon_type",
    "auth_orientation",
    "outcome",
)
REDTEAM_COLUMNS = ("time", "user", "src_host", "dst_host")
STATS_FILE = "_ingest_stats.json"


# --- pure helpers (unit tested) ------------------------------------------------------


def parse_missing(value: str | None) -> str | None:
    """LANL writes missing values as '?'."""
    return None if value is None or value == MISSING else value


def is_machine_account(user: str) -> bool:
    """Machine accounts end in '$', e.g. 'C625$@DOM1'."""
    return user.split("@", 1)[0].endswith("$")


def user_sample_score(user: str, seed: int) -> float:
    """A stable pseudo-random number in [0, 1) for a user, fixed by the seed."""
    digest = hashlib.sha256(f"{seed}:{user}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def keep_user(user: str | None, redteam_users: frozenset[str], seed: int, rate: float) -> bool:
    """Decide whether a source user belongs to the slice."""
    user = parse_missing(user)
    if user is None or is_machine_account(user):
        return False
    return user in redteam_users or user_sample_score(user, seed) < rate


def day_of(seconds: int) -> int:
    return seconds // SECONDS_PER_DAY


def day_range(first_rt_day: int, last_rt_day: int, baseline_days: int) -> tuple[int, int, int]:
    """Return (start_day, end_day, days_short): the continuous range to keep.

    ``days_short`` is how many baseline days are missing because the range hit day 0.
    """
    wanted = first_rt_day - baseline_days
    start = max(0, wanted)
    return start, last_rt_day, start - wanted


# --- reading ---------------------------------------------------------------------------


def _string_types(columns: tuple[str, ...]) -> dict[str, pa.DataType]:
    return {c: (pa.int64() if c == "time" else pa.string()) for c in columns}


def read_redteam(path: Path) -> pa.Table:
    """Read redteam.txt(.gz): time,user@domain,source computer,destination computer."""
    table = pacsv.read_csv(
        pa.input_stream(str(path), compression="detect"),
        read_options=pacsv.ReadOptions(column_names=list(REDTEAM_COLUMNS)),
        convert_options=pacsv.ConvertOptions(column_types=_string_types(REDTEAM_COLUMNS)),
    )
    if table.num_rows == 0:
        raise ValueError(f"red-team file is empty: {path}")
    return table


def open_auth(path: Path, block_size_bytes: int) -> pacsv.CSVStreamingReader:
    """Stream auth.txt(.gz) as Arrow record batches. Values stay raw strings ('?' kept)."""
    return pacsv.open_csv(
        pa.input_stream(str(path), compression="detect"),
        read_options=pacsv.ReadOptions(
            column_names=list(AUTH_COLUMNS), block_size=block_size_bytes
        ),
        convert_options=pacsv.ConvertOptions(
            column_types=_string_types(AUTH_COLUMNS), strings_can_be_null=False
        ),
    )


# --- normalization ---------------------------------------------------------------------


def _nullif(col: str) -> str:
    return f"nullif(b.{col}, '{MISSING}')"


NORMALIZE_SQL = f"""
SELECT
    'lanl:' || b.line_no                                  AS event_id,
    make_timestamp(b.time * 1000000)                      AS timestamp,
    'lanl'                                                AS source,
    NULL::VARCHAR                                         AS dataset_id,
    {_nullif("src_user")}                                 AS user,
    {_nullif("src_host")}                                 AS src_host,
    {_nullif("dst_host")}                                 AS dst_host,
    {_nullif("auth_orientation")}                         AS event_type,
    {_nullif("logon_type")}                               AS logon_type,
    {_nullif("auth_type")}                                AS auth_type,
    CASE b.outcome WHEN 'Success' THEN 'success'
                   WHEN 'Fail' THEN 'failure' END         AS outcome,
    NULL::VARCHAR                                         AS process,
    NULL::VARCHAR                                         AS command_line,
    to_json({{
        'time': b.time, 'src_user': b.src_user, 'dst_user': b.dst_user,
        'src_host': b.src_host, 'dst_host': b.dst_host, 'auth_type': b.auth_type,
        'logon_type': b.logon_type, 'auth_orientation': b.auth_orientation,
        'outcome': b.outcome
    }})::VARCHAR                                          AS raw,
    rt.time IS NOT NULL                                   AS label,
    []::VARCHAR[]                                         AS technique_ids,
    b.time // {SECONDS_PER_DAY}                           AS day
FROM batch b
JOIN keep_users k ON k.user = b.src_user
LEFT JOIN redteam rt
    ON  rt.time = b.time AND rt.user = b.src_user
    AND rt.src_host = b.src_host AND rt.dst_host = b.dst_host
WHERE b.time >= $start_time AND b.time < $end_time
ORDER BY b.line_no
"""

MATCHED_KEYS_SQL = """
SELECT DISTINCT rt.time, rt.user, rt.src_host, rt.dst_host
FROM batch b
JOIN redteam rt
    ON  rt.time = b.time AND rt.user = b.src_user
    AND rt.src_host = b.src_host AND rt.dst_host = b.dst_host
"""


@dataclass
class LanlIngestStats:
    auth_lines_read: int = 0
    events_written: int = 0
    users_kept: int = 0
    redteam_users: int = 0
    redteam_rows: int = 0
    redteam_rows_matched: int = 0
    labeled_events: int = 0
    start_day: int = 0
    end_day: int = 0
    baseline_days_short: int = 0
    days_written: list[int] = field(default_factory=list)


class _DayWriters:
    """One Parquet file per day: <out_dir>/day=<n>/part-0.parquet."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.writers: dict[int, pq.ParquetWriter] = {}

    def write(self, day: int, table: pa.Table) -> None:
        if day not in self.writers:
            path = self.out_dir / f"day={day}" / "part-0.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            self.writers[day] = pq.ParquetWriter(path, table.schema, compression="zstd")
        self.writers[day].write_table(table)

    def close(self) -> list[int]:
        for w in self.writers.values():
            w.close()
        return sorted(self.writers)


def ingest_lanl(
    auth_path: Path,
    redteam_path: Path,
    out_dir: Path,
    *,
    seed: int,
    user_sample_rate: float,
    baseline_days: int,
    block_size_bytes: int = 64 * 1024 * 1024,
    overwrite: bool = False,
) -> LanlIngestStats:
    """Stream the auth file into day-partitioned Parquet. Returns counts for the summary."""
    if out_dir.exists() and any(out_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out_dir} is not empty; pass overwrite=True to replace it")
        _clear_previous_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    redteam = read_redteam(redteam_path)
    rt_times = redteam.column("time").to_numpy()
    redteam_users = frozenset(redteam.column("user").to_pylist())
    first_day, last_day = day_of(int(rt_times.min())), day_of(int(rt_times.max()))
    start_day, end_day, short = day_range(first_day, last_day, baseline_days)
    if short:
        log.warning(
            "red-team events start on day %d, so only %d of %d baseline days exist "
            "before them (range starts at day 0)",
            first_day,
            baseline_days - short,
            baseline_days,
        )
    stats = LanlIngestStats(
        redteam_users=len(redteam_users),
        redteam_rows=redteam.num_rows,
        start_day=start_day,
        end_day=end_day,
        baseline_days_short=short,
    )
    start_time, end_time = start_day * SECONDS_PER_DAY, (end_day + 1) * SECONDS_PER_DAY

    con = duckdb.connect()
    con.register("redteam_src", redteam)
    con.execute("CREATE TABLE redteam AS SELECT DISTINCT * FROM redteam_src")

    decisions: dict[str, bool] = {}
    kept_users: set[str] = set()
    matched_keys: set[tuple] = set()
    writers = _DayWriters(out_dir)
    batches = 0
    try:
        for batch in open_auth(auth_path, block_size_bytes):
            n = batch.num_rows
            line_no = pa.array(
                np.arange(stats.auth_lines_read + 1, stats.auth_lines_read + n + 1, dtype=np.int64)
            )
            stats.auth_lines_read += n
            times = batch.column("time")
            if pc.max(times).as_py() < start_time:
                continue

            batch_keep = []
            for user in pc.unique(batch.column("src_user")).to_pylist():
                if user not in decisions:
                    decisions[user] = keep_user(user, redteam_users, seed, user_sample_rate)
                if decisions[user]:
                    batch_keep.append(user)
            con.register("keep_users", pa.table({"user": pa.array(batch_keep, pa.string())}))
            con.register("batch", pa.Table.from_batches([batch]).append_column("line_no", line_no))

            out = con.sql(
                NORMALIZE_SQL, params={"start_time": start_time, "end_time": end_time}
            ).to_arrow_table()
            matched_keys.update(con.execute(MATCHED_KEYS_SQL).fetchall())

            if out.num_rows:
                kept_users.update(pc.unique(out.column("user")).to_pylist())
                stats.events_written += out.num_rows
                stats.labeled_events += pc.sum(out.column("label")).as_py() or 0
                days = out.column("day")
                for day in pc.unique(days).to_pylist():
                    part = conform(out.filter(pc.equal(days, day)))
                    validate_rows(part, limit=5)
                    writers.write(day, part)

            batches += 1
            if batches % 20 == 0:
                log.info(
                    "read %s lines, kept %s events (day %d)",
                    f"{stats.auth_lines_read:,}",
                    f"{stats.events_written:,}",
                    day_of(pc.max(times).as_py()),
                )
            if pc.min(times).as_py() >= end_time:
                break  # the file is time-sorted: nothing later can be in range
    finally:
        stats.days_written = writers.close()
        con.close()

    stats.users_kept = len(kept_users)
    stats.redteam_rows_matched = len(matched_keys)
    (out_dir / STATS_FILE).write_text(json.dumps(asdict(stats), indent=2))
    return stats


def _clear_previous_output(out_dir: Path) -> None:
    """Remove a previous run's output: only day=*/part-*.parquet files and the stats file."""
    for f in out_dir.glob("day=*/part-*.parquet"):
        f.unlink()
    for d in out_dir.glob("day=*"):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()
    (out_dir / STATS_FILE).unlink(missing_ok=True)
    if any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} holds files this loader did not write; not touching it")


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--auth", type=Path, default=settings.paths.raw_lanl / "auth.txt.gz")
    p.add_argument("--redteam", type=Path, default=settings.paths.raw_lanl / "redteam.txt.gz")
    p.add_argument("--out", type=Path, default=settings.paths.processed_lanl)
    p.add_argument("--overwrite", action="store_true", help="replace a previous run's output")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for f in (args.auth, args.redteam):
        if not f.exists():
            log.error("missing %s: download it by hand (see README)", f)
            return 1
    cfg = settings.lanl
    stats = ingest_lanl(
        args.auth,
        args.redteam,
        args.out,
        seed=cfg.seed,
        user_sample_rate=cfg.user_sample_rate,
        baseline_days=cfg.baseline_days,
        block_size_bytes=cfg.block_size_mb * 1024 * 1024,
        overwrite=args.overwrite,
    )
    print(json.dumps(asdict(stats), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
