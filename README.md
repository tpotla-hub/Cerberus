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

## Triage agent (milestone 3)

```bash
ollama pull llama3.2:3b
ollama create cerberus-llama3.2-3b -f config/ollama/cerberus-llama3.2-3b.Modelfile
uv run python scripts/download_attack.py                  # MITRE ATT&CK v20.1 into data/attack/
uv run python scripts/evaluate_agent.py --source otrf --n-alerted 2 --n-eval-only 3
```

A hand-written tool loop (no agent framework) reads one incident, calls at most six
read-only tools over label-free DuckDB views, and answers through a `submit_verdict` tool.
Code validates the verdict, drops unknown ATT&CK IDs and counts citations of events the
model was never shown. A plain-code policy (`src/cerberus/policy/autoclose.py`) decides
between auto-close and the analyst queue; shadow mode is on by default. Results go to the
`verdicts` and `llm_calls` tables. Responses are cached on disk under `data/cache/llm/`.

Development runs on a local Ollama model. The Claude API backend is locked until both
`CERBERUS_LLM_BACKEND=anthropic` and `CERBERUS_ALLOW_API=1` are set; each run stops before
its estimated spend passes `llm.run_budget_usd` (default $1).

**Known leak in the OTRF evaluation:** OTRF host and domain names (such as `MORDORDC` and
`theshire.local`) hint that the data comes from an attack lab. Host names are kept because
they are real evidence, so an LLM may lean on them; OTRF agent numbers are a coverage
check, not detection performance. LANL has no such hint.
