# Demo video: shot list (about 2 minutes)

Record at 1080p with the terminal font enlarged. Use the existing database and cached
runs: **nothing in the demo makes a paid API call.** Don't show `.env`, shell history or
anything with a key in it.

| # | Time | Shot | Say (roughly) |
|---|---|---|---|
| 1 | 0:00–0:12 | README top: title, the results table | "Cerberus triages SOC alerts: cheap scoring on everything, an LLM on the top slice, a plain-code policy, and a human queue." |
| 2 | 0:12–0:30 | The Mermaid diagram in the README (GitHub render) | Follow one alert: window, score, threshold, incident, agent, policy, queue or shadow auto-close, decision log. |
| 3 | 0:30–0:45 | Terminal: `uv run python eval/evaluate.py --no-write`, scroll to the scoring variants table | "On LANL test days, scoring catches 82% of red-team events and cuts review load by 79%. The 95% target held on validation, not on test, and I report that." |
| 4 | 0:45–1:20 | Browser: `uv run streamlit run src/cerberus/queue/app.py`. Open one queued LANL incident. Show the verdict, rationale, risk signals and cited events, then **Override** with a reason code and save | "The analyst sees the agent's verdict and evidence, but never the labels or whether the policy would have closed it. Every decision is appended to a log." |
| 5 | 1:20–1:35 | `docs/results.md`, LLM agent table | "At a 0.9 confidence policy nothing auto-closes, so the LLM adds context but no false-positive reduction yet. Lowering the bar would close a real attack." |
| 6 | 1:35–1:50 | `src/cerberus/policy/autoclose.py`, then `tests/test_policy.py` | "The decision to skip a human is plain code with a test for every condition. The model can't close anything." |
| 7 | 1:50–2:00 | README Limitations section | "Short baseline, small samples, coarse labels: they're all listed. About $0.15 of API spend for the whole project." |

Before recording: check that `uv run pytest` is green, close other tabs, and pick an
incident that loads quickly. LANL incidents take about 3 seconds.
