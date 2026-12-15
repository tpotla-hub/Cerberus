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
