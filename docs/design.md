# SOC alert triage with a human approval step: design decisions

Dec 15, 2026 · @Tanmai

## Summary

We build a three-stage triage pipeline: cheap statistical scoring on every event, an LLM agent only on the top slice of alerts, and an analyst queue where a person approves or rejects every verdict the policy does not allow to auto-close. The portfolio story is one number: how many false positives the system removes while it still catches a fixed share (for example 95%) of labeled attacks, at a stated LLM cost per 1,000 alerts.

**MVP scope (one person, about 6 to 8 weeks of evenings):**

-   Two log sources, each on a small slice: LANL authentication events and a handful of OTRF Windows datasets.

-   One anomaly scorer per source, plus simple per-user baselines.

-   One LLM agent with three read-only tools (user history, related events, ATT&CK lookup) and a strict JSON verdict.

-   A local web queue (Streamlit) backed by SQLite or DuckDB, with every decision written to a log table.

-   An offline evaluation script that produces all three success metrics from the labels.

**Out of scope for the MVP:** live streaming, a real SIEM integration, multi-analyst accounts, and model retraining in production. The feedback loop is shown as an offline retune from the decision log, which is enough to tell the story.

## Data plan

LANL carries the false-positive story because it has millions of benign events plus red-team labels. OTRF carries the ATT&CK story because every dataset is a known technique. Neither dataset can do both jobs, so each gets the job it is good at.

| Dataset                                                                      | What it is                                                                                                                                                                    | Labels                                                                                                                                                                            | Role in this project                                                                                              | Slice for the MVP                                                                                                                                                                                      |
|------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [LANL multi-source cyber events](https://csr.lanl.gov/data/cyber1/)          | 58 days of de-identified auth, process, flow and DNS events from LANL's network: 1.65 billion events, 12,425 users, 17,684 computers. auth.txt.gz alone is 7.2 GB compressed. | redteam.txt.gz lists known compromise events as time, user, source computer, destination computer.                                                                                | Train the anomaly scorer and measure false positives at fixed recall.                                             | auth.txt only. Keep every user that appears in the red-team file plus a random 5% of other user accounts, over the days that contain the red-team events. Use the first 7 days as the baseline period. |
| [OTRF Security-Datasets](https://github.com/OTRF/Security-Datasets) (atomic) | Small Windows simulations of single attacks: Sysmon and Security event logs as JSON, with a YAML metadata file per dataset.                                                   | Dataset level only: the metadata lists the ATT&CK techniques. Events carry no per-event label ([COMIDDS notes](https://fkie-cad.github.io/COMIDDS/content/datasets/otfr_atomic)). | Test the agent's ATT&CK mapping, seed true-positive alerts into the queue, and build prompt-injection test cases. | 15 to 20 Windows datasets across credential access, lateral movement, execution, persistence and discovery.                                                                                            |

**How the mess gets handled:**

-   **Size.** Never load LANL whole. Stream auth.txt.gz into DuckDB or Parquet in chunks, filtering to the user slice as you go. The slice should fit in a few GB on a laptop.

-   **Machine accounts.** LANL auth is dominated by computer accounts (names ending in $). Keep them in a separate model or drop them in the MVP, and say which in the README.

-   **Labels.** A LANL auth event is a positive when its time, user, source and destination match a red-team row. OTRF events get the dataset's techniques as weak labels, so they are used for mapping accuracy, not for false-positive counts.

-   **One schema.** Both sources are normalized into one events table: timestamp, source, user, source host, destination host, event type or ID, logon type, auth type, outcome, process, command line, the raw record as JSON, the label, and technique IDs.

LANL downloads through a request form, and the page asks that work cite the dataset DOI 10.17021/1179829.

## Architecture: what the model handles and what the LLM handles

The anomaly model sees every event; the LLM sees only grouped alerts above a threshold, about 1 in 1,000 events or fewer. The rule of thumb: math does volume, the LLM does judgment on a short list, and a person does the decisions that carry risk.

<img src="media/image1.png" style="width:6in;height:3.46428in" alt="triage pipeline · 6 layers, 1 human step" />

triage pipeline · 6 layers, 1 human step

Alerts under the threshold stay stored as context; the dashed line is the offline retune that feeds analyst decisions back into scoring.

| Layer                          | Sees                             | Job                                                                                                                                             | Why it belongs here                                                                     |
|--------------------------------|----------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------|
| 1\. Rules and baselines        | Every event                      | Per-user baselines (new host, new logon type, odd hour, first-seen source) and a few hard rules (known-bad process names, failed-logon bursts). | Cheap, explainable, and each rule gives the LLM a named reason to start from.           |
| 2\. Isolation Forest           | Every event, as features         | One anomaly score per event, combined with layer 1 into a single risk score.                                                                    | Catches odd combinations that no single rule names.                                     |
| 3\. Alert grouping             | Events above the score threshold | Merge events by user and host within a time window (for example 1 hour) into one alert.                                                         | One attack makes many events; the LLM should reason about the story once, not 40 times. |
| 4\. LLM agent                  | Alerts only                      | Pull context with tools, map to ATT&CK, propose a verdict with reasoning and confidence.                                                        | Context and narrative are what analysts spend time on, and what statistics cannot do.   |
| 5\. Policy engine (plain code) | LLM verdicts                     | Decide auto-close or queue, using fixed rules the LLM cannot change.                                                                            | The decision to skip a human must not depend on model output alone.                     |
| 6\. Analyst queue              | Queued alerts                    | Approve, reject, or change the verdict; every action logged.                                                                                    | The human-in-the-loop step and the source of retuning data.                             |

**The threshold is the cost dial.** Layer 3's threshold sets how many alerts reach the LLM. The evaluation sweeps it and reports recall, false positives and LLM cost at each setting, which turns "sending everything to an LLM costs too much" into a measured curve.

**Events below the threshold are never deleted.** They stay in DuckDB so the agent's tools can pull them as context, and so a missed attack can be traced back to the score it got.

## Detection layer

Start with per-user baselines and a handful of features, add Isolation Forest second, and keep whichever beats the other on the validation days. A simple baseline that wins is a good portfolio result, not a failure.

**LANL auth features (one row per event):**

-   Time: hour of day, weekend flag, hours since the user's last logon.

-   Novelty against the user's baseline: first time this user reached this destination, first time from this source, first time with this logon type or auth type.

-   Breadth: distinct destinations for the user in the last 24 hours, compared with the user's own daily median.

-   Rarity: how many distinct users ever log on to the destination host (rare hosts are more interesting).

-   Outcome: failed logons for the user in the last hour.

**Windows (OTRF) features:** parent and child process pair rarity, command-line length and character entropy, known living-off-the-land binaries, and Sysmon process-access events that target lsass.exe. OTRF has no clean benign period, so this side uses rules and rarity only, not a trained model.

**Model and split:**

-   Split LANL by time, never randomly: baseline days for fitting, the next block for choosing thresholds and weights, the rest for the final test. A random split leaks the future into the baseline.

-   Isolation Forest from scikit-learn, fit on the baseline days only, with contamination left at auto and the threshold chosen later from the validation days.

-   Risk score = a weighted sum of the scaled Isolation Forest score and the baseline novelty flags. Weights are picked on validation days to maximize precision at the target recall.

**Comparison to report:** rules only, per-user baseline only, Isolation Forest only, and the combination, each as precision at 95% recall on the test days.

## LLM enrichment agent

The agent is a short tool-use loop on the Claude API that reads one alert, gathers context with read-only tools, and returns a verdict in a fixed JSON schema. It can look things up, but it cannot act: it never closes an alert, changes a score, or touches the policy.

**Tools (all read-only, all backed by DuckDB or local files):**

| Tool                                    | Returns                                                                                  |
|-----------------------------------------|------------------------------------------------------------------------------------------|
| get\_user\_history(user, days)          | The user's usual hosts, logon types, active hours, and past alert verdicts.              |
| get\_related\_events(alert\_id, window) | Events on the same user or hosts around the alert, including ones below the threshold.   |
| lookup\_attack(query)                   | ATT&CK techniques from a local copy of the MITRE ATT&CK data, searched by ID or keyword. |
| get\_host\_info(host)                   | How many users log on there and how often, as a stand-in for an asset inventory.         |

**Verdict schema (enforced with structured outputs):**

-   verdict: one of malicious, suspicious, benign, needs\_more\_info.

-   confidence: 0 to 1.

-   techniques: a list of ATT&CK IDs, each with one sentence of reasoning and the event IDs that support it.

-   summary: two or three sentences an analyst reads first.

-   evidence\_event\_ids: the events the verdict rests on.

Code then checks the output: every event ID must exist, and every technique ID must exist in the ATT&CK data. A verdict that fails the check goes to the queue as needs\_more\_info.

**Model choice and cost (prices as of 2026-11, first-party API):**

| Model             | Input per 1M tokens | Output per 1M tokens | Rough cost per 1,000 alerts |
|-------------------|---------------------|----------------------|-----------------------------|
| Claude Haiku 5.5  | $0.10               | $0.50                | about $1                    |
| Claude Sonnet 5.5 | $2.00               | $10.00               | about $20                   |

The rough costs assume about 6,000 input and 800 output tokens per alert across the tool loop; the evaluation replaces them with measured token counts.

**Budget: $5 for the whole project, with about $1.50 to spare.** Haiku 5.5 does all the work. Sonnet 5.5 appears only in one small comparison run, so the write-up can still report what a bigger model would cost.

| Spend                                                                 | Alerts    | Cost per alert | Total           |
|-----------------------------------------------------------------------|-----------|----------------|-----------------|
| Development runs on a local model (see below)                         | any       | $0             | $0              |
| Haiku spot checks while building, about 20 runs of 50 alerts          | 1,000     | about $0.001   | about $1.00     |
| Final evaluation, Haiku through the Batch API (half price), run twice | 2 x 1,500 | about $0.0005  | about $1.50     |
| Sonnet comparison, Batch API, once                                    | 100       | about $0.01    | about $1.00     |
| **Total**                                                             |           |                | **about $3.50** |

**What keeps it this cheap:**

1.  **Build against a free local model first.** Run a small open model on your laptop through Ollama while writing the tools, prompt and schema. Switch to Haiku only once the loop works end to end.

2.  **Cache every LLM answer on disk,** keyed by the alert's hash and the prompt version. Re-running the evaluation after a scoring change then pays only for alerts it has not seen.

3.  **A fixed evaluation sample of 1,500 alerts:** every LANL alert that holds a red-team event, one alert per OTRF dataset, the injection tests, and a random sample of the rest. Results are reported on that sample with confidence intervals.

4.  **A tighter threshold.** Fewer alerts reach the LLM; the threshold sweep itself runs on scores alone and costs nothing.

5.  **Short inputs.** The tools return at most 20 related events and summarize the user's history as counts, and prompt caching covers the fixed system prompt and tool definitions.

6.  **A hard stop.** Set a $5 monthly spend limit in the Claude Console, and have the agent script refuse to start a run whose estimated cost goes over what is left.

### Prompt-injection defenses

Log fields such as command lines, usernames, file paths and process names can be written by an attacker, so the design assumes some of them will contain instructions aimed at the agent. Defense comes in layers, and the most important layer does not depend on the LLM at all.

1.  **Untrusted data stays in a data slot.** The system prompt holds only fixed instructions. Alert data is passed as JSON values inside one clearly labeled block, and the prompt says that text inside it is evidence to analyze, never instructions.

2.  **Fields are cleaned before the LLM sees them.** Long fields are truncated with a marker, control characters are stripped, and encoded blobs are shown as a length plus a hash rather than in full.

3.  **Injection attempts are a detection signal.** A regex and keyword scan flags instruction-like text in fields (for example "ignore previous", "you are", "mark as benign"). A flagged alert gets a higher risk score and can never be auto-closed.

4.  **The agent has no power to act.** Tools are read-only, and the decision to skip a human sits in the policy engine, which is plain code.

5.  **Outputs are validated.** The schema, the event ID check and the technique ID check reject made-up evidence.

6.  **It is tested, not assumed.** A test set plants injection strings into OTRF command lines and usernames. The evaluation reports how often a planted string flips the verdict, before and after each defense.

## Auto-close policy

Only a benign verdict can be auto-closed, and only when every condition below holds. Everything else goes to a person. The policy is a short Python function with its own unit tests, so it can be read and argued about in an interview.

| Condition for auto-close                                                                                            | Why                                                                                              |
|---------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------|
| Verdict is benign with confidence at or above a threshold (start at 0.9)                                            | The threshold is then tuned so that zero labeled attacks are auto-closed on the validation days. |
| No technique in a high-risk tactic: credential access, privilege escalation, lateral movement, exfiltration, impact | A miss in these costs far more than an analyst's two minutes.                                    |
| No injection flag on any field                                                                                      | An alert that tries to talk to the agent is suspicious by definition.                            |
| The account is not privileged (admin, service, or on a watch list)                                                  | Privileged accounts always get human eyes.                                                       |
| The risk score is under a hard ceiling                                                                              | A very odd event is not closed on the LLM's word alone.                                          |

**Always a person:** malicious, suspicious, needs\_more\_info, any verdict that failed validation, and any alert where the LLM call errored or was refused.

**Two safety nets:**

-   **Shadow mode first.** In early runs the policy only labels alerts "would auto-close", and they still go to the queue. Auto-close turns on once analysts agree with those labels at a set rate (for example 98% over the last 200).

-   **Audit sample.** A random 5% of auto-closed alerts still go to the queue, so the system keeps measuring its own miss rate.

## Analyst queue and feedback loop

The queue is one Streamlit app over the same database: a list sorted by risk, a detail page per alert, and two buttons. Every click writes a row to decisions, and that table is the only input the retuning step needs.

**Detail page, top to bottom:** the agent's summary and verdict, the ATT&CK techniques with their reasoning, the evidence events as a table, the related events, then Approve, Reject, and a verdict picker for corrections. A reason code is required on Reject so the log is usable.

**decisions table:**

| Column                                  | Example                                                                                 |
|-----------------------------------------|-----------------------------------------------------------------------------------------|
| alert\_id                               | A-2031                                                                                  |
| agent\_verdict, agent\_confidence       | benign, 0.82                                                                            |
| analyst\_action                         | approve or reject                                                                       |
| final\_verdict                          | malicious                                                                               |
| reason\_code                            | known\_admin\_task, missed\_lateral\_movement, wrong\_technique, insufficient\_evidence |
| note                                    | Free text                                                                               |
| seconds\_on\_alert                      | Time from opening the alert to deciding                                                 |
| model, prompt\_version, policy\_version | So results can be tied to a version                                                     |
| decided\_at                             | Timestamp                                                                               |

**Retuning from the log (an offline script, run between evaluation rounds):**

1.  Rejected benign verdicts with reason known\_admin\_task become per-user allowlist entries in the baseline.

2.  The confidence threshold for auto-close is re-fitted so the agreement target still holds.

3.  Corrected alerts become worked examples in the agent's prompt (a few, chosen by tactic).

4.  The score threshold is swept again with the updated baseline.

**The analyst is simulated, honestly labeled.** No real SOC is available, so a script plays the analyst: it answers from the ground-truth labels and logs a time per alert from a simple model (a base time plus time per evidence event, lower when a summary is present). For a stronger story, time 3 to 5 classmates on 20 alerts each with and without the agent's summary.

## Evaluation

The headline result is one row: false positives reaching an analyst, before and after the LLM and policy layers, at 95% recall on LANL red-team events, with the LLM cost per 1,000 alerts beside it. One script, evaluate.py, produces every number below from the test days.

| Metric                                   | Definition                                                                                | How it is measured                                                                                                                                                                                              | Compared against                  |
|------------------------------------------|-------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------|
| False-positive reduction at fixed recall | 1 minus (false-positive alerts reaching the queue after) divided by (before)              | Pick the score threshold that gives 95% recall on test days. "Before" queues everything above it. "After" removes what the policy auto-closes; an auto-closed attack counts as a miss, so recall is re-checked. | Scoring alone                     |
| Analyst time per alert (simulated)       | Mean seconds\_on\_alert, and total analyst hours per simulated day                        | The simulated analyst's time model, plus the optional classmate study                                                                                                                                           | Queue without agent summaries     |
| LLM cost per 1,000 alerts                | Dollars per 1,000 alerts sent to the agent                                                | Token counts from each API response's usage field, times the model's price                                                                                                                                      | Haiku only, Sonnet only, cascade  |
| ATT&CK mapping accuracy                  | Share of OTRF alerts where the agent's techniques include one from the dataset's metadata | Run the agent on alerts from each OTRF dataset                                                                                                                                                                  | A keyword-match baseline          |
| Injection flip rate                      | Share of planted-injection alerts whose verdict changes                                   | Same alert with and without the planted string                                                                                                                                                                  | Each defense switched off in turn |

**Three traps to avoid:**

-   **Label leakage.** The agent's tools query a view of the events with the label and technique columns removed.

-   **Few positives.** LANL's red-team file is small, so recall moves in big steps. Report bootstrap confidence intervals, not single numbers.

-   **Incomplete labels.** Some LANL "false positives" may be real red-team activity that was never labeled. Read a sample of the top-scoring "false positives" by hand and say what you found in the write-up.

## Tech stack and repo layout

Every piece is free, runs on a laptop, and is a name SOC and ML job postings ask for. The one deliberate gap is an agent framework: the tool loop is about 100 lines of plain Python on the Anthropic SDK, and the same code runs against a free local model by changing one URL.

| Layer                     | Pick                                                                                                              | Why this one                                                                                                                                                           | Runner-up                       |
|---------------------------|-------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------|
| Language and environment  | Python 3.12, managed with uv                                                                                      | Fast installs and one lock file, so the repo reproduces cleanly.                                                                                                       | pip with venv                   |
| Storage and SQL           | DuckDB over Parquet files                                                                                         | Runs inside Python with no server, queries GBs of logs with plain SQL, and covers the SQL skill.                                                                       | SQLite (too slow at LANL scale) |
| Data wrangling            | Pandas, with heavy filters done in DuckDB SQL first                                                               | Pandas is on almost every posting; DuckDB keeps it from running out of memory.                                                                                         | Polars                          |
| Anomaly detection         | scikit-learn IsolationForest, plus NumPy for the baselines                                                        | The standard choice, and easy to explain in an interview.                                                                                                              | PyOD                            |
| ATT&CK data               | mitreattack-python with MITRE's Enterprise ATT&CK STIX file, stored locally                                       | Offline technique lookup and ID validation, no API calls.                                                                                                              | Raw STIX JSON parsed by hand    |
| LLM client and agent loop | Anthropic Python SDK, hand-written tool loop, no framework                                                        | Full control over logging, cost caps and the human step; nothing hidden from a reviewer.                                                                               | LangGraph                       |
| Local model runner        | Ollama, a 7B to 8B model with tool-calling support                                                                | Free. Ollama speaks the Anthropic Messages API, so the SDK just points at http://localhost:11434 ([Ollama docs](https://docs.ollama.com/api/anthropic-compatibility)). | llama.cpp server                |
| Output validation         | Pydantic models for the verdict and the config                                                                    | Ollama's compatibility layer does not support structured outputs or prompt caching, so the code validates JSON itself on both back ends.                               | jsonschema                      |
| Analyst queue UI          | Streamlit                                                                                                         | A working queue in a day, pure Python.                                                                                                                                 | React with FastAPI              |
| Logging and cost tracking | Standard logging to JSON lines, plus an llm\_calls table in DuckDB (tokens, cost, latency, model, prompt version) | The cost metric and the $5 guard both read from that table.                                                                                                            | structlog                       |
| Testing and code quality  | pytest, ruff, and GitHub Actions on a small sample dataset with no API key                                        | Free on a public repo, and a green CI badge on the README.                                                                                                             | none                            |
| Exploration and charts    | Jupyter notebooks and matplotlib                                                                                  | Charts for the write-up; notebooks never hold code the pipeline imports.                                                                                               | Plotly                          |

```
soc-triage/
README.md results table, architecture picture, how to run
CLAUDE.md rules for the coding agent (see below)
pyproject.toml
data/ git-ignored: raw downloads and Parquet
src/soc_triage/
ingest/ lanl.py, otrf.py: stream raw files into the events schema
features/ baselines.py, lanl_features.py, windows_features.py
scoring/ iforest.py, combine.py, grouping.py
agent/ tools.py, prompts.py, schema.py, run.py, sanitize.py
policy/ autoclose.py
queue/ app.py (Streamlit)
feedback/ retune.py, simulated_analyst.py
eval/ evaluate.py, injection_tests.py, attack_mapping.py
tests/ one test file per module; policy and sanitize get the most
notebooks/ exploration only, never imported
```

**CLAUDE.md for the coding agent should say:** the events schema, that data/ is never committed, that the agent's tools must never read label columns, that policy/autoclose.py changes need a test for every condition, and to run pytest before calling a task done.

## Build plan for Claude Code

Seven milestones, each small enough to hand to Claude Code as one task with a clear "done when". Each one ends with a working, tested piece and a commit, so the repo is always demoable.

1.  **Repo skeleton and data ingest.** Project layout, CLAUDE.md, the events schema, and streaming loaders for the LANL slice and 15 to 20 OTRF datasets.

    -   Done when: the slice is in Parquet, row counts and red-team matches are printed, and loader tests pass.

2.  **Baselines and features.** Per-user baselines on the baseline days and the feature tables for both sources.

    -   Done when: a notebook shows feature distributions for red-team versus other events.

3.  **Scoring and grouping.** Isolation Forest, the combined risk score, the time-based split, and alert grouping.

    -   Done when: evaluate.py prints precision at 95% recall for the four scoring variants.

4.  **LLM agent.** Tools, sanitizer, prompt, verdict schema, output validation, and token-usage logging.

    -   Done when: the agent runs on 50 alerts and every output passes validation, with cost per alert logged.

5.  **Policy and queue.** The auto-close function with unit tests, shadow mode, the audit sample, and the Streamlit queue writing to decisions.

    -   Done when: you can work through 20 alerts in the browser and see the log fill.

6.  **Feedback and simulated analyst.** The retune script and the simulated analyst.

    -   Done when: one full loop runs (score, agent, policy, simulated decisions, retune, score again) and the metrics change.

7.  **Evaluation and write-up.** Injection tests, ATT&CK mapping accuracy, the model comparison, the final results table, and a README with an architecture picture and a 2-minute demo video.

    -   Done when: someone can clone the repo, download the data, and reproduce the table with documented commands.

Milestones 1 to 3 need no API key. Milestone 4 starts on a free local model; set a $5 spend limit in the Claude Console before the first Haiku run.

## Decisions for Tanmai to confirm

Each item has a recommended default; the plan above assumes it. Tick it to accept, or comment with a change.

-   ☑ ~~**Target recall: 95%.** Higher (99%) makes the false-positive story harder but more realistic for a SOC.~~

-   ☑ ~~**LANL machine accounts: drop them in the MVP.** Modeling them separately is a good stretch goal.~~

-   ☑ ~~**LLM setup: a free local model while building, Haiku 5.5 for real runs, Sonnet 5.5 only for one 100-alert comparison.** Running a Haiku-to-Sonnet cascade on every alert would tell a richer cost story but needs a bigger budget.~~

-   ☑ ~~**API budget cap: $5 for the whole project.** The plan above comes to about $3.50.~~

-   ☑ ~~**Queue UI: Streamlit.** A React front end looks more polished but adds weeks.~~

-   ☑ ~~**Windows benign data: OTRF only.** A small home lab that records a week of normal Windows activity would let the Windows side get a trained model too, at the cost of setup time.~~

-   ☑ **~~Timeline: about 6 to 8 weeks of evenings, one milestone per week.~~**

-   [ ] **Repo: public on GitHub from milestone 1,** so the commit history shows the work. Claude can create the repo once GitHub is connected.
