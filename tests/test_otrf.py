import json
from datetime import datetime

import duckdb
import pytest

from cerberus.ingest.otrf import (
    STATS_FILE,
    acting_user,
    event_type,
    ingest_otrf,
    parse_metadata,
    parse_timestamp,
)
from cerberus.ingest.otrf_datasets import DATASETS
from cerberus.schema import ARROW_SCHEMA
from tests.conftest import FIXTURES

DATASET_ID = "SDWIN-000000000001"


def test_parse_metadata_techniques_tactics_and_host_files():
    meta = parse_metadata(FIXTURES / "otrf" / DATASET_ID / "metadata.yaml")
    assert meta.dataset_id == DATASET_ID
    assert meta.title == "Synthetic LSASS Access And Logons"
    # unquoted 001 (read as int 1 by YAML) is padded back; duplicates are dropped
    assert meta.technique_ids == ("T1003.001", "T1021.002", "T1047")
    assert meta.tactic_ids == ("TA0006", "TA0008", "TA0002")
    assert len(meta.host_files) == 1
    assert meta.host_files[0].endswith("/host/synthetic.zip")


def test_parse_metadata_rejects_non_metadata(tmp_path):
    bad = tmp_path / "x.yaml"
    bad.write_text("- just\n- a list\n")
    with pytest.raises(ValueError, match="not an OTRF metadata file"):
        parse_metadata(bad)


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (
            {"EventID": "1", "User": "THESHIRE\\pgustavo", "AccountName": "SYSTEM"},
            "pgustavo@THESHIRE",
        ),
        (
            {"EventID": "4624", "SubjectUserName": "WKS5$", "SubjectDomainName": "D",
             "TargetUserName": "bob", "TargetDomainName": "D"},
            "bob@D",
        ),
        (
            {"EventID": "4688", "SubjectUserName": "alice", "SubjectDomainName": "D",
             "TargetUserName": "-"},
            "alice@D",
        ),
        ({"EventID": "10", "AccountName": "SYSTEM", "Domain": "NT AUTHORITY"}, None),
    ],
)  # fmt: skip
def test_acting_user(record, expected):
    assert acting_user(record) == expected


def test_event_type_normalizes_channel_case():
    assert event_type({"Channel": "security", "EventID": "4624"}) == "Security:4624"
    assert event_type({"Channel": "Microsoft-Windows-Sysmon/Operational", "EventID": 10}) == (
        "Sysmon:10"
    )
    assert event_type({"Channel": "Custom/Log", "EventID": "7"}) == "Custom/Log:7"


def test_parse_timestamp_prefers_utc_fields():
    rec = {"@timestamp": "2020-09-21T22:58:49.789Z", "EventTime": "2020-09-21 18:58:47"}
    assert parse_timestamp(rec) == datetime(2020, 9, 21, 22, 58, 49, 789000)
    assert parse_timestamp({"UtcTime": "2020-09-21 22:59:04.250"}).second == 4
    with pytest.raises(ValueError):
        parse_timestamp({"EventTime": "2020-09-21 18:58:47"})


def test_ingest_otrf_end_to_end(otrf_raw, tmp_path):
    out = tmp_path / "processed_otrf"
    stats = ingest_otrf(otrf_raw, out, [DATASET_ID])
    ds = stats.datasets[0]
    assert (ds.events, ds.bad_lines) == (6, 2)

    path = out / f"{DATASET_ID}.parquet"
    rows = duckdb.sql(f"SELECT * FROM read_parquet('{path}') ORDER BY event_id").fetchall()
    rows = [dict(zip(ARROW_SCHEMA.names, r, strict=True)) for r in rows]
    by_type = {r["event_type"]: r for r in rows}
    assert len(rows) == 6
    assert all(r["label"] is None for r in rows)
    assert all(r["technique_ids"] == ["T1003.001", "T1021.002", "T1047"] for r in rows)
    assert all(r["source"] == "otrf" and r["dataset_id"] == DATASET_ID for r in rows)

    logon = by_type["Security:4624"]
    assert (logon["user"], logon["src_host"], logon["outcome"]) == (
        "pgustavo@THESHIRE",
        "172.18.39.5",
        "success",
    )
    assert (logon["logon_type"], logon["auth_type"]) == ("3", "Kerberos")
    assert by_type["Security:4625"]["outcome"] == "failure"
    assert by_type["Security:4625"]["src_host"] == "WORKSTATION5"
    assert by_type["Sysmon:10"]["process"].endswith("powershell.exe")
    assert by_type["Sysmon:10"]["user"] is None
    assert by_type["PowerShell:4104"]["command_line"] == "Invoke-Mimikatz -DumpCreds"
    assert by_type["Security:4688"]["process"].endswith("cmd.exe")
    assert json.loads(by_type["Sysmon:1"]["raw"])["AccountName"] == "SYSTEM"
    assert json.loads((out / STATS_FILE).read_text())[0]["events"] == 6


def test_dataset_list_is_the_approved_twenty():
    assert len(DATASETS) == 20
    assert set(DATASETS.values()) == {
        "credential_access",
        "lateral_movement",
        "execution",
        "persistence",
        "discovery",
    }
