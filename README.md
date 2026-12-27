# Cerberus

A SOC alert triage pipeline with a human approval step. Cheap statistical scoring runs
over every user-hour of activity. An LLM agent reads only the alerts that pass a
threshold, a plain-code policy decides between auto-close and the analyst queue, and an
analyst queue handles the rest. Every decision is logged.

Built on public data: the LANL comprehensive cyber-security events (authentication logs
with red-team labels) and 20 OTRF Security-Datasets (Windows attack simulations with
ATT&CK labels). Design: [docs/design.md](docs/design.md). Full results with confidence
intervals: [docs/results.md](docs/results.md).

## Results at a glance

LANL test days 12..29, thresholds chosen on validation days 7..11. Intervals are 95%.

| | Result |
|---|---|
| Red-team event recall | **82.1%** (317/386; 74.8–87.9%). The 95% target held on validation (95.9%), not on test |
| Review load removed by scoring | **78.9%** (41,476 of 196,769 user-hour windows alerted) |
| False-positive incidents reaching an analyst | 18,693 after scoring; **unchanged after the LLM and policy**: at confidence 0.9 the policy auto-closes 0/20 non-attack incidents in a fresh, unseen test sample (upper bound 17%), and 0/40 in the earlier samples |
| Attacks the policy would auto-close | 0/20 in the fresh test sample, 0/40 in the earlier samples |
| LLM cost | **$1.02 per 1,000 incidents** (Claude Haiku 5.5, fresh sample; $0.96–1.08). About $0.27 spent on the whole project |
| Prompt injection (20 OTRF attack cases, planted instructions) | The scan flagged 20/20, and 0 would auto-close even with the scan off. With every defense on, 0/20 verdicts moved toward benign (10 became *more* suspicious). Without the prompt's untrusted-data warning, 5/20 moved toward benign |
| ATT&CK mapping (OTRF, 30 cases) | Agent 7/30 exact matches vs 1/30 for a keyword baseline (top 3) |
| Scoring variants | Rules only, baseline only, Isolation Forest only and combined, all in [docs/results.md](docs/results.md) |

What this shows. Scoring does most of the work. The LLM layer adds context for the
analyst: a verdict, a rationale, ATT&CK techniques and cited events, with 0 citations of
events it was never shown. At a policy strict enough never to close a sampled attack,
though, it closes nothing, so it doesn't yet reduce false positives. Haiku called 6 of
40 sampled red-team incidents benign, and lowering the confidence threshold to 0.71 would
auto-close one of them. That is why it stays at 0.9.

**Isolation Forest alone had higher test recall than the combined score** (93.3% vs
82.1%), but it raised almost twice as many alerts: 77,934 test windows against 41,476,
and 24,029 false-positive incidents against 18,693. On validation days, where the choice
was made, the combined score had nearly twice the precision at 95% recall (0.74% vs
0.40%, with 10,316 alerts vs 19,643). Switching now
because of the test-day numbers would be tuning on test, so the pipeline keeps the
combined score and reports both.

A final check on 40 fresh test incidents that no earlier run had seen matched the
earlier sample. Red-team incidents called benign: 4/20 in both. Other incidents called
benign: 11/20 vs 8/20. Would auto-close: 0 in both.

## How it works

```mermaid
flowchart LR
    A[Raw logs<br/>LANL auth + OTRF] --> B[Normalize<br/>one events schema]
    B --> C[Window features<br/>per user, 1 hour]
    C --> D[Score every window<br/>per-user baseline + Isolation Forest]
    D --> E{Over threshold?}
    E -- no --> F[Kept, not queued<br/>agent tools can read it]
    E -- yes --> G[Group into incidents<br/>same user, gap of 1 window or less]
    G --> H[LLM agent<br/>read-only tools, label-free views,<br/>ATT&CK lookup, strict verdict tool]
    H --> I[Policy engine<br/>plain code, confidence 0.9,<br/>risk signals block auto-close]
    I -- needs a person --> J[Analyst queue<br/>approve / override / escalate]
    I -- benign, every check passes --> K["Auto-close<br/>shadow mode: logged, not applied,<br/>5% audit sample"]
    J --> L[(Decision log<br/>append-only)]
    K --> L
    L -. "retune on validation days only:<br/>allowlist pairs, threshold re-sweep" .-> D
```

The original design picture is [docs/media/image1.png](docs/media/image1.png). The build
differs from it in four ways. It scores user-hour windows, not single events. The queue
offers approve, override and escalate. The retune adds an allowlist and re-sweeps the
threshold, but doesn't refit baselines; worked prompt examples were tried and not
adopted. Auto-close runs in shadow mode.

**Guardrails worth knowing about**
- The agent's tools query views with the label and technique columns removed. Incident
  IDs are neutral, and events are shown as short references.
- Log fields are untrusted. They are cleaned (control characters stripped, long fields
  cut, encoded blobs hashed) and wrapped in a delimited data block. A regex scan flags
  instruction-like text, and a flagged incident can never auto-close.
- Each verdict is checked in code. A cited event that was never shown is counted as
  hallucinated and blocks auto-close, and unknown ATT&CK IDs are dropped.
- Paid API calls are locked behind `CERBERUS_ALLOW_API=1`. Every run has a hard dollar
  cap, checked against a worst-case estimate before each call, and every response is
  cached on disk.

## Limitations

- **Short LANL baseline.** Red-team activity starts on day 1, so only day 0 is clean.
  Baseline windows that hold red-team events are left out of the fit, but any unlabeled
  attacker activity on days 0–6 was learned as normal.
- **Recall drops out of sample.** The threshold reached 95.9% recall on validation and
  82.1% on test. Validation holds 267 red-team events, 261 of them on one day. Nothing
  was retuned on test days. A threshold tuned on test reaches 95.1% at 31% review
  reduction, and docs/results.md shows it as a labeled reference only.
- **The LLM layer removes no false positives at the chosen policy.** See above.
- **Injection can cause false alarms.** Even with every defense on, planted text moved
  10 of 20 verdicts toward malicious, so an attacker or a noisy log field could raise
  alerts. All 20 test cases were attack simulations, so the effect on benign incidents
  wasn't tested.
- **Small agent samples.** 40 to 80 incidents per comparison, stratified half red-team
  and half other, so rates are per stratum and the intervals are wide.
- **Labels are coarse.** LANL marks only events that match a red-team row exactly. In
  an AI-reviewed hand-read of the top 15 "false positives" ([docs/fp_review.md](docs/fp_review.md)),
  5 come from accounts the red team also used, so precision is probably understated.
  OTRF labels are per dataset, not per event.
- **OTRF is a coverage check, not detection performance.** It has no benign period, so
  its models are fit on the windows they score (5 of 20 datasets alert). Its host names
  (`MORDORDC`, `theshire.local`) also hint that it comes from an attack lab, which an LLM
  could lean on.
- **The feedback loop uses a simulated analyst** that answers from the labels: a best
  case. Tanmai's 20 real queue decisions are used for evaluation only.
- **The LANL clock has an unknown offset,** so `off_hours_ratio` is rough.
- **Not built:** the Batch API, and the Sonnet comparison and Haiku-to-Sonnet cascade
  (future work, see below).

## Reproduce

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Data is never committed.

```bash
uv sync                                    # add --group notebooks for the notebook
uv run pytest && uv run ruff check . && uv run ruff format --check .
```

1. **Data.** Request LANL at https://csr.lanl.gov/data/cyber1/ (cite DOI 10.17021/1179829)
   and put `auth.txt.gz` and `redteam.txt.gz` in `data/raw/lanl/`. Then:
   ```bash
   uv run python scripts/download_otrf.py     # 20 OTRF datasets (~20 MB zipped)
   uv run python scripts/download_attack.py   # MITRE ATT&CK v20.1
   uv run python -m cerberus.ingest.lanl      # ~5 min; days 0..29, 5% user sample + red-team users
   uv run python -m cerberus.ingest.otrf
   uv run python scripts/data_summary.py
   ```
2. **Scoring** (free):
   ```bash
   uv run python scripts/evaluate_scoring.py --source lanl
   uv run python scripts/evaluate_scoring.py --source otrf
   ```
3. **Agent.** Runs free on a local model through Ollama
   (`ollama create cerberus-llama3.2-3b -f config/ollama/cerberus-llama3.2-3b.Modelfile`).
   Claude runs need an API key and cost money:
   ```bash
   uv run python scripts/evaluate_agent.py --source otrf --n-alerted 2 --n-eval-only 3   # local
   CERBERUS_LLM_BACKEND=anthropic CERBERUS_LLM_MODEL=claude-haiku-5-5 CERBERUS_ALLOW_API=1 \
     uv run python scripts/evaluate_agent.py --source lanl --n-redteam 20 --n-other 20 --budget 0.5
   ```
4. **Analyst queue:** `uv run streamlit run src/cerberus/queue/app.py`. It never shows
   labels, the OTRF dataset, the source, or whether the policy would have auto-closed
   the incident.
5. **Feedback loop:** `uv run python scripts/run_loop.py`. This is a free plan with a
   cost estimate; add `--run` with `CERBERUS_ALLOW_API=1` for the paid run.
6. **Evaluation:**
   ```bash
   uv run python eval/evaluate.py             # free: rebuilds docs/results.md from stored runs
   uv run python eval/injection_tests.py      # free dry run + cost; --run to pay
   uv run python eval/final_check.py          # free dry run + cost; --run to pay
   ```

LLM responses are cached under `data/cache/llm/`, so rerunning a finished case costs
nothing. Without the cache, re-running the agent steps makes new paid calls, and Claude's
answers can differ from run to run.

## Repository layout

```
src/cerberus/   ingest, features, scoring, agent, policy, queue, feedback, evaluation
scripts/        data download, scoring, agent and loop runners
eval/           evaluate.py (results table), injection_tests.py, final_check.py
notebooks/      feature_distributions.ipynb (exploration only, never imported)
docs/           design.md, results.md, fp_review.md, demo_shot_list.md, media/
tests/          pytest on tiny synthetic fixtures; no data, no API key
```

## Future work

- Sonnet 5.5 on the same samples, and a Haiku-to-Sonnet cascade on uncertain verdicts,
  to see whether a stronger model is calibrated enough for auto-close to save work.
- A per-user red-team label for LANL, to measure how much of the false-positive count is
  unlabeled attacker activity.
- A longer clean baseline, for example a different LANL slice or a home-lab Windows
  capture.

## License

The code is MIT-licensed; see [LICENSE](LICENSE). The datasets are not part of this
repository and keep their own terms: LANL's cyber-security events (cite DOI
10.17021/1179829) and OTRF Security-Datasets.
