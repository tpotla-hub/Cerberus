# Cerberus

A SOC alert triage pipeline with a human approval step: statistical scoring on every
event, an LLM agent on the top slice of alerts, a plain-code auto-close policy, and an
analyst queue. Design: [docs/design.md](docs/design.md).

## Setup

```bash
uv sync
uv run pytest
uv run ruff check .
```

## Data (milestone 1)

Data is never committed. Put the files under `data/raw/` by hand:

- **LANL** (request form at https://csr.lanl.gov/data/cyber1/, cite DOI 10.17021/1179829):
  `data/raw/lanl/auth.txt.gz` and `data/raw/lanl/redteam.txt.gz`.
- **OTRF**: `uv run python scripts/download_otrf.py` fetches the 20 chosen atomic datasets.

Then:

```bash
uv run python -m cerberus.ingest.lanl     # streams auth.txt.gz into data/processed/lanl/
uv run python -m cerberus.ingest.otrf     # normalizes OTRF into data/processed/otrf/
uv run python scripts/data_summary.py
```

LANL machine accounts (user names ending in `$`) are dropped in the MVP.

## Scoring (milestone 2)

```bash
uv run python scripts/evaluate_scoring.py --source otrf   # coverage check, see below
uv run python scripts/evaluate_scoring.py --source lanl   # once the LANL slice is ingested
```

Builds per-user window features from the events, scores them with per-user baselines and
an Isolation Forest, and writes `windows`, `alerts` and `incidents` tables to
`data/cerberus.duckdb`. On LANL the threshold is chosen on validation days for 95% recall
of red-team events and reported on test days. **OTRF results are a coverage check, not
detection performance:** OTRF has no benign period, so its models are fit on the windows
they score, and labels are dataset-level only.
