"""Normalize OTRF Security-Datasets (atomic, Windows) into the events schema.

Each dataset folder under data/raw/otrf/<dataset_id>/ holds metadata.yaml and one or more
zip archives of Windows event JSON (one event per line). The ATT&CK techniques in the
metadata are applied to every event of the dataset as weak labels (``technique_ids``);
``label`` stays null because the events carry no per-event ground truth.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zipfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from cerberus.config import load_settings
from cerberus.ingest.otrf_datasets import DATASETS
from cerberus.schema import ARROW_SCHEMA, conform, validate_rows

log = logging.getLogger(__name__)

EMPTY_VALUES = frozenset({"", "-", "null", "None"})
MAX_MEMBER_BYTES = 2 * 1024**3  # refuse absurd archive members (zip-bomb guard)
WRITE_BATCH_ROWS = 50_000
STATS_FILE = "_ingest_stats.json"

# Event IDs where the account the event is about is the Target*, not the Subject*.
TARGET_USER_EVENTS = frozenset({4624, 4625, 4634, 4647, 4768, 4769, 4771, 4776})

CHANNEL_NAMES = {
    "security": "Security",
    "microsoft-windows-sysmon/operational": "Sysmon",
    "microsoft-windows-powershell/operational": "PowerShell",
    "windows powershell": "WindowsPowerShell",
    "system": "System",
}


@dataclass(frozen=True)
class DatasetMeta:
    dataset_id: str
    title: str
    technique_ids: tuple[str, ...]
    tactic_ids: tuple[str, ...]
    host_files: tuple[str, ...]


def _technique_id(technique: object, sub: object) -> str | None:
    if technique is None:
        return None
    tid = str(technique).strip().upper()
    if sub is None or str(sub).strip() == "":
        return tid
    # YAML 1.1 reads an unquoted 001 as the integer 1, so pad numbers back to 3 digits.
    sub_s = f"{sub:03d}" if isinstance(sub, int) else str(sub).strip()
    return f"{tid}.{sub_s}"


def parse_metadata(path: Path) -> DatasetMeta:
    """Read an OTRF metadata YAML: ID, title, ATT&CK technique and tactic IDs, host files."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    if not isinstance(doc, dict) or "id" not in doc:
        raise ValueError(f"not an OTRF metadata file: {path}")

    techniques: list[str] = []
    tactics: list[str] = []
    for mapping in doc.get("attack_mappings") or []:
        tid = _technique_id(mapping.get("technique"), mapping.get("sub-technique"))
        if tid and tid not in techniques:
            techniques.append(tid)
        for tactic in mapping.get("tactics") or []:
            if tactic not in tactics:
                tactics.append(str(tactic))

    host_files = tuple(
        f["link"]
        for f in doc.get("files") or []
        if isinstance(f, dict) and f.get("type") == "Host" and f.get("link")
    )
    return DatasetMeta(
        dataset_id=str(doc["id"]),
        title=str(doc.get("title", "")),
        technique_ids=tuple(techniques),
        tactic_ids=tuple(tactics),
        host_files=host_files,
    )


# --- field mapping -------------------------------------------------------------------


def _get(record: dict, *keys: str) -> str | None:
    """First non-empty value among ``keys``, as a string. '-' and '' count as empty."""
    for key in keys:
        value = record.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text not in EMPTY_VALUES:
            return text
    return None


def _event_id_int(record: dict) -> int | None:
    try:
        return int(str(record.get("EventID")).strip())
    except ValueError:
        return None


def event_type(record: dict) -> str | None:
    channel = _get(record, "Channel")
    eid = _get(record, "EventID")
    if channel is None and eid is None:
        return None
    name = CHANNEL_NAMES.get((channel or "").lower(), channel or "unknown")
    return f"{name}:{eid}" if eid else name


def _with_domain(name: str | None, domain: str | None) -> str | None:
    if name is None:
        return None
    if "\\" in name:  # Sysmon writes DOMAIN\user
        dom, _, user = name.partition("\\")
        return f"{user}@{dom}" if dom else user
    if "@" in name or domain is None:
        return name
    return f"{name}@{domain}"


def acting_user(record: dict) -> str | None:
    """The account the event is about, as user@DOMAIN.

    Logon-type events name it in Target*, most others in Subject*; Sysmon uses User.
    AccountName/Domain are not used: on Sysmon events they name the Sysmon service.
    """
    target = _with_domain(_get(record, "TargetUserName"), _get(record, "TargetDomainName"))
    subject = _with_domain(_get(record, "SubjectUserName"), _get(record, "SubjectDomainName"))
    sysmon = _with_domain(_get(record, "User"), None)
    if _event_id_int(record) in TARGET_USER_EVENTS:
        order = (target, subject, sysmon)
    else:
        order = (subject, sysmon, target)
    return next((u for u in order if u), None)


def outcome(record: dict) -> str | None:
    kind = (_get(record, "EventType") or "").upper()
    if kind == "AUDIT_SUCCESS":
        return "success"
    if kind == "AUDIT_FAILURE":
        return "failure"
    return None


def parse_timestamp(record: dict) -> datetime:
    """UTC time of the event: @timestamp, else UtcTime/TimeCreated (EventTime is local)."""
    for key in ("@timestamp", "UtcTime", "TimeCreated"):
        text = _get(record, key)
        if text:
            ts = datetime.fromisoformat(text.replace("Z", "+00:00"))
            if ts.tzinfo is not None:
                ts = ts.astimezone(UTC).replace(tzinfo=None)
            return ts
    raise ValueError("record has no usable timestamp")


def normalize_record(record: dict, meta: DatasetMeta, ordinal: int) -> dict:
    """Map one Windows event (OTRF/Mordor JSON) onto the events schema."""
    return {
        "event_id": f"otrf:{meta.dataset_id}:{ordinal}",
        "timestamp": parse_timestamp(record),
        "source": "otrf",
        "dataset_id": meta.dataset_id,
        "user": acting_user(record),
        "src_host": _get(record, "WorkstationName", "IpAddress", "SourceHostname", "SourceIp"),
        "dst_host": _get(record, "Hostname", "Computer"),
        "event_type": event_type(record),
        "logon_type": _get(record, "LogonType"),
        "auth_type": _get(record, "AuthenticationPackageName"),
        "outcome": outcome(record),
        "process": _get(record, "Image", "NewProcessName", "SourceImage", "ProcessName"),
        "command_line": _get(record, "CommandLine", "ScriptBlockText"),
        "raw": json.dumps(record, sort_keys=True, ensure_ascii=False),
        "label": None,
        "technique_ids": list(meta.technique_ids),
    }


# --- reading archives ------------------------------------------------------------------


@dataclass
class DatasetStats:
    dataset_id: str
    title: str
    technique_ids: list[str]
    events: int = 0
    bad_lines: int = 0


@dataclass
class OtrfIngestStats:
    datasets: list[DatasetStats] = field(default_factory=list)

    @property
    def events(self) -> int:
        return sum(d.events for d in self.datasets)


def iter_records(archive: Path, stats: DatasetStats) -> Iterator[dict]:
    """Yield JSON records from every .json member of a zip, without extracting to disk."""
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                raise ValueError(f"{archive}:{info.filename} is too large ({info.file_size} B)")
            with zf.open(info) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        stats.bad_lines += 1
                        continue
                    if isinstance(record, dict):
                        yield record
                    else:
                        stats.bad_lines += 1


def ingest_dataset(folder: Path, out_dir: Path) -> DatasetStats:
    """Normalize one dataset folder into <out_dir>/<dataset_id>.parquet."""
    meta = parse_metadata(folder / "metadata.yaml")
    archives = sorted(folder.glob("*.zip"))
    if not archives:
        raise FileNotFoundError(f"no .zip archives in {folder}")
    stats = DatasetStats(meta.dataset_id, meta.title, list(meta.technique_ids))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{meta.dataset_id}.parquet"
    tmp = path.with_suffix(".parquet.part")
    rows: list[dict] = []
    with pq.ParquetWriter(tmp, ARROW_SCHEMA, compression="zstd") as writer:

        def flush() -> None:
            table = conform(pa.Table.from_pylist(rows, schema=ARROW_SCHEMA))
            validate_rows(table, limit=5)
            writer.write_table(table)
            rows.clear()

        for archive in archives:
            for record in iter_records(archive, stats):
                stats.events += 1
                rows.append(normalize_record(record, meta, stats.events))
                if len(rows) >= WRITE_BATCH_ROWS:
                    flush()
        if rows:
            flush()
    tmp.replace(path)
    if stats.bad_lines:
        log.warning("%s: skipped %d unparseable lines", meta.dataset_id, stats.bad_lines)
    return stats


def ingest_otrf(raw_dir: Path, out_dir: Path, dataset_ids: list[str]) -> OtrfIngestStats:
    stats = OtrfIngestStats()
    for dataset_id in dataset_ids:
        ds = ingest_dataset(raw_dir / dataset_id, out_dir)
        log.info("%s: %d events, techniques %s", dataset_id, ds.events, ",".join(ds.technique_ids))
        stats.datasets.append(ds)
    (out_dir / STATS_FILE).write_text(json.dumps([asdict(d) for d in stats.datasets], indent=2))
    return stats


def main(argv: list[str] | None = None) -> int:
    settings = load_settings()
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--raw", type=Path, default=settings.paths.raw_otrf)
    p.add_argument("--out", type=Path, default=settings.paths.processed_otrf)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    missing = [d for d in DATASETS if not (args.raw / d / "metadata.yaml").exists()]
    if missing:
        log.error("missing datasets %s: run scripts/download_otrf.py first", missing)
        return 1
    stats = ingest_otrf(args.raw, args.out, list(DATASETS))
    print(f"{len(stats.datasets)} datasets, {stats.events:,} events -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
