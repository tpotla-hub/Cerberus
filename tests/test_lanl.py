import json
import logging
from pathlib import Path

import duckdb
import pytest

from cerberus.ingest.lanl import (
    STATS_FILE,
    day_range,
    ingest_lanl,
    is_machine_account,
    keep_user,
    parse_missing,
    user_sample_score,
)
from cerberus.schema import ARROW_SCHEMA

SEED = 7


# --- pure helpers ------------------------------------------------------------------


def test_parse_missing_question_mark():
    assert parse_missing("?") is None
    assert parse_missing(None) is None
    assert parse_missing("Kerberos") == "Kerberos"
    assert parse_missing("??") == "??"  # only the exact marker counts


@pytest.mark.parametrize(
    ("user", "machine"),
    [
        ("C625$@DOM1", True),
        ("C625$", True),
        ("U66@DOM1", False),
        ("ANONYMOUS LOGON@C586", False),
        ("U$66@DOM1", False),  # '$' must end the account name
    ],
)
def test_is_machine_account(user, machine):
    assert is_machine_account(user) is machine


def test_keep_user_drops_machine_and_missing_even_at_full_rate():
    rt = frozenset({"C1$@DOM1"})
    assert not keep_user("C1$@DOM1", rt, SEED, 1.0)
    assert not keep_user("?", rt, SEED, 1.0)
    assert not keep_user(None, rt, SEED, 1.0)


def test_keep_user_always_keeps_redteam_users():
    assert keep_user("U66@DOM1", frozenset({"U66@DOM1"}), SEED, 0.0)
    assert not keep_user("U99@DOM1", frozenset({"U66@DOM1"}), SEED, 0.0)


def test_user_sample_is_repeatable_with_the_seed():
    users = [f"U{i}@DOM1" for i in range(4000)]

    def sample(seed):
        return {u for u in users if keep_user(u, frozenset(), seed, 0.05)}

    first, again, other = sample(SEED), sample(SEED), sample(SEED + 1)
    assert first == again
    assert first != other
    assert 0.03 < len(first) / len(users) < 0.07
    assert 0.0 <= user_sample_score("U1@DOM1", SEED) < 1.0


@pytest.mark.parametrize(
    ("first", "last", "baseline", "expected"),
    [
        (10, 20, 7, (3, 20, 0)),
        (7, 9, 7, (0, 9, 0)),
        (3, 4, 7, (0, 4, 4)),  # range clipped at day 0: 4 baseline days missing
    ],
)
def test_day_range(first, last, baseline, expected):
    assert day_range(first, last, baseline) == expected


# --- end to end on the fixtures ------------------------------------------------------


def _run(lanl_raw, out: Path, rate: float, block_size_bytes: int = 1 << 20):
    auth, redteam = lanl_raw
    return ingest_lanl(
        auth,
        redteam,
        out,
        seed=SEED,
        user_sample_rate=rate,
        baseline_days=7,
        block_size_bytes=block_size_bytes,
    )


def _read(out: Path) -> list[dict]:
    rows = duckdb.sql(
        f"SELECT * FROM read_parquet('{out}/**/*.parquet', hive_partitioning=true) "
        "ORDER BY event_id"
    ).fetchall()
    cols = [*ARROW_SCHEMA.names, "day"]
    return [dict(zip(cols, r, strict=True)) for r in rows]


def test_ingest_labels_redteam_matches(lanl_raw, tmp_path, caplog):
    out = tmp_path / "processed"
    with caplog.at_level(logging.WARNING):
        stats = _run(lanl_raw, out, rate=0.0)

    assert "baseline days exist" in caplog.text
    assert (stats.start_day, stats.end_day, stats.baseline_days_short) == (0, 4, 4)
    assert stats.redteam_rows == 3
    assert stats.redteam_rows_matched == 2
    assert stats.labeled_events == 3  # the day-3 match appears twice in auth
    assert stats.users_kept == 1
    assert stats.days_written == [0, 3, 4]

    rows = {r["event_id"]: r for r in _read(out)}
    assert set(rows) == {f"lanl:{n}" for n in (2, 3, 6, 7, 8, 9, 10, 11, 12)}
    assert {k for k, r in rows.items() if r["label"]} == {"lanl:7", "lanl:8", "lanl:12"}
    assert rows["lanl:12"]["day"] == 4
    assert json.loads((out / STATS_FILE).read_text())["events_written"] == 9


def test_ingest_parses_missing_values_and_outcome(lanl_raw, tmp_path):
    out = tmp_path / "processed"
    _run(lanl_raw, out, rate=0.0)
    row = {r["event_id"]: r for r in _read(out)}["lanl:3"]
    assert row["dst_host"] is None
    assert row["auth_type"] is None
    assert row["logon_type"] is None
    assert row["outcome"] == "failure"
    assert row["event_type"] == "TGS"
    assert row["source"] == "lanl" and row["dataset_id"] is None
    assert json.loads(row["raw"])["dst_user"] == "?"  # raw keeps the original text


def test_ingest_drops_machine_accounts_and_keeps_sampled_users(lanl_raw, tmp_path):
    out = tmp_path / "processed"
    stats = _run(lanl_raw, out, rate=1.0)
    users = {r["user"] for r in _read(out)}
    assert users == {"U66@DOM1", "U99@DOM1"}
    assert stats.users_kept == 2
    assert not any(u.split("@")[0].endswith("$") for u in users)


def test_ingest_is_the_same_across_batch_sizes(lanl_raw, tmp_path):
    one = _run(lanl_raw, tmp_path / "one", rate=0.0)
    many = _run(lanl_raw, tmp_path / "many", rate=0.0, block_size_bytes=150)
    assert many.labeled_events == one.labeled_events
    assert _read(tmp_path / "one") == _read(tmp_path / "many")


def test_ingest_refuses_to_overwrite_without_flag(lanl_raw, tmp_path):
    out = tmp_path / "processed"
    _run(lanl_raw, out, rate=0.0)
    with pytest.raises(FileExistsError):
        _run(lanl_raw, out, rate=0.0)
    auth, redteam = lanl_raw
    stats = ingest_lanl(
        auth, redteam, out, seed=SEED, user_sample_rate=0.0, baseline_days=7, overwrite=True
    )
    assert stats.events_written == 9
