"""Print row counts and label coverage for the processed data.

Exits with status 1 if LANL data is present but no red-team row matched an auth event.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb

from cerberus.config import load_settings
from cerberus.db import parquet_glob, sql_literal
from cerberus.ingest import lanl, otrf


def _has_parquet(d: Path) -> bool:
    return d.exists() and any(d.rglob("*.parquet"))


def summarize(processed_lanl: Path, processed_otrf: Path, redteam_path: Path) -> dict:
    con = duckdb.connect()
    out: dict = {"rows_per_source": {}}

    if _has_parquet(processed_lanl):
        src = sql_literal(parquet_glob(processed_lanl))
        con.execute(
            f"CREATE VIEW lanl AS SELECT * FROM read_parquet({src}, hive_partitioning=false)"
        )
        rows, users, labeled = con.execute(
            "SELECT count(*), count(DISTINCT user), count(*) FILTER (WHERE label) FROM lanl"
        ).fetchall()[0]
        out["rows_per_source"]["lanl"] = rows
        out["lanl_users_kept"] = users
        out["lanl_labeled_auth_events"] = labeled
        if redteam_path.exists():
            con.register("redteam", lanl.read_redteam(redteam_path))
            in_file, matched = con.execute(
                """
                SELECT (SELECT count(*) FROM redteam),
                       (SELECT count(*) FROM (SELECT DISTINCT * FROM redteam) r
                        WHERE EXISTS (
                            SELECT 1 FROM lanl e
                            WHERE e.label AND epoch(e.timestamp)::BIGINT = r.time
                              AND e.user = r.user AND e.src_host = r.src_host
                              AND e.dst_host = r.dst_host))
                """
            ).fetchall()[0]
            out["redteam_rows_in_file"] = in_file
            out["redteam_rows_matched"] = matched
        stats_file = processed_lanl / lanl.STATS_FILE
        if stats_file.exists():
            s = json.loads(stats_file.read_text())
            out["lanl_day_range"] = [s["start_day"], s["end_day"]]
            out["lanl_baseline_days_short"] = s["baseline_days_short"]
            out["lanl_auth_lines_read"] = s["auth_lines_read"]

    if _has_parquet(processed_otrf):
        src = sql_literal(parquet_glob(processed_otrf))
        con.execute(f"CREATE VIEW otrf AS SELECT * FROM read_parquet({src})")
        per_ds = con.execute(
            """
            SELECT dataset_id, count(*) AS events, any_value(technique_ids) AS techniques
            FROM otrf GROUP BY dataset_id ORDER BY dataset_id
            """
        ).fetchall()
        out["rows_per_source"]["otrf"] = sum(n for _, n, _ in per_ds)
        titles = {}
        stats_file = processed_otrf / otrf.STATS_FILE
        if stats_file.exists():
            titles = {d["dataset_id"]: d["title"] for d in json.loads(stats_file.read_text())}
        out["otrf_events_per_dataset"] = [
            {"dataset_id": d, "title": titles.get(d, ""), "events": n, "techniques": t}
            for d, n, t in per_ds
        ]
    return out


def print_summary(s: dict) -> None:
    print("Rows per source")
    for source in ("lanl", "otrf"):
        n = s["rows_per_source"].get(source)
        print(f"  {source:<6} {n:>12,}" if n is not None else f"  {source:<6} {'(no data)':>12}")

    if "lanl" in s["rows_per_source"]:
        print("\nLANL")
        if "lanl_auth_lines_read" in s:
            print(f"  auth lines read            {s['lanl_auth_lines_read']:>12,}")
        if "lanl_day_range" in s:
            a, b = s["lanl_day_range"]
            short = s["lanl_baseline_days_short"]
            note = f"  (baseline short by {short} days)" if short else ""
            print(f"  day range kept             {f'{a}..{b}':>12}{note}")
        print(f"  users kept                 {s['lanl_users_kept']:>12,}")
        if "redteam_rows_in_file" in s:
            print(f"  red-team rows in file      {s['redteam_rows_in_file']:>12,}")
            print(f"  red-team rows matched      {s['redteam_rows_matched']:>12,}")
        print(f"  auth events labeled        {s['lanl_labeled_auth_events']:>12,}")

    if "otrf_events_per_dataset" in s:
        print("\nOTRF events per dataset")
        for d in s["otrf_events_per_dataset"]:
            techs = ",".join(d["techniques"])
            print(f"  {d['dataset_id']}  {d['events']:>8,}  {techs:<12} {d['title']}")


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = p.parse_args(argv)

    s = summarize(
        settings.paths.processed_lanl,
        settings.paths.processed_otrf,
        settings.paths.raw_lanl / "redteam.txt.gz",
    )
    print(json.dumps(s, indent=2)) if args.json else print_summary(s)
    if "lanl" in s["rows_per_source"] and s.get("redteam_rows_matched", 0) == 0:
        print("\nERROR: no red-team row matched an auth event", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
