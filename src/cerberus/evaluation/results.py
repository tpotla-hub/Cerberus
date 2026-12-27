"""Milestone 7: every number in the results table, computed from stored runs (no LLM call).

Rules that hold throughout:
* LANL scoring numbers are on test days 12..29 at thresholds chosen on validation days
  7..11. The one exception is a reference row whose threshold is chosen on test days for
  95% recall; it is labelled as tuned on test and never used for a decision.
* Agent numbers use only Claude Haiku triage-v2 verdicts (the adopted prompt) from
  complete runs. Labels are read here, by the harness, never by the agent.
* Small samples get exact (Clopper-Pearson) 95% intervals; event recall gets a cluster
  bootstrap over red-team windows; costs get a bootstrap over cases.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from cerberus.agent.attack import AttackIndex, parent_of
from cerberus.agent.triage import VerdictRow
from cerberus.config import Settings
from cerberus.evaluation.attack_baseline import common_names, executables, predict
from cerberus.evaluation.rules import rules_score
from cerberus.evaluation.runs import latest_complete
from cerberus.evaluation.stats import clopper_pearson, mean_ci, recall_ci
from cerberus.feedback.loop import group_incidents
from cerberus.feedback.retune import would_close
from cerberus.scoring.combine import threshold_for_recall

# Haiku triage-v2 runs on LANL alerted incidents: the M4 sample and the M6 loop's v2 phase.
LANL_AGENT_RUNS = ("lanl-20261218T040944", "loop-20261227T184501-triage-v2")
OTRF_AGENT_RUN = "otrf-20261217T190509"
HAIKU = "claude-haiku-5-5"


@dataclass(frozen=True)
class Prop:
    """k of n with an exact 95% interval."""

    k: int
    n: int

    @property
    def rate(self) -> float:
        return self.k / self.n if self.n else float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return clopper_pearson(self.k, self.n)

    def fmt(self, digits: int = 0) -> str:
        if not self.n:
            return "n/a"
        lo, hi = self.ci
        return f"{self.k}/{self.n} ({self.rate:.{digits}%}; {lo:.{digits}%}-{hi:.{digits}%})"


@dataclass(frozen=True)
class ScoringRow:
    name: str
    threshold: float
    val_recall: float
    test_recall: tuple[float, float, float]
    caught: int
    labeled: int
    precision: Prop  # alerted test windows holding a red-team event
    alerts: int
    windows: int
    incidents: int
    fp_incidents: int
    note: str = ""

    @property
    def review_reduction(self) -> float:
        return 1 - self.alerts / self.windows


def variant_scores(windows: pd.DataFrame, settings: Settings) -> dict[str, np.ndarray]:
    w = settings.scoring.default_weight
    return {
        "rules only": rules_score(windows),
        "baseline only": windows["baseline_pct"].to_numpy(),
        "Isolation Forest only": windows["iforest_pct"].to_numpy(),
        f"combined (w={w:.2f})": windows["anomaly_score"].to_numpy(),
    }


def scoring_row(
    name: str,
    windows: pd.DataFrame,
    scores: np.ndarray,
    threshold: float,
    settings: Settings,
    note: str = "",
) -> ScoringRow:
    val = (windows["split"] == "validation").to_numpy()
    test = (windows["split"] == "test").to_numpy()
    lab = windows["n_labeled"].to_numpy()
    hit = scores >= threshold
    ev = settings.evaluation
    rec = recall_ci(lab[test], hit[test], ev.bootstrap, ev.seed)
    inc = group_incidents(
        windows[test & hit], settings.features.window_seconds, settings.scoring.max_gap_windows
    )
    return ScoringRow(
        name=name,
        threshold=float(threshold),
        val_recall=float(lab[val & hit].sum() / lab[val].sum()),
        test_recall=rec,
        caught=int(lab[test & hit].sum()),
        labeled=int(lab[test].sum()),
        precision=Prop(int((hit & test & (lab > 0)).sum()), int((hit & test).sum())),
        alerts=int((hit & test).sum()),
        windows=int(test.sum()),
        incidents=len(inc),
        fp_incidents=sum(not red for _, red in inc),
        note=note,
    )


def scoring_table(windows: pd.DataFrame, settings: Settings) -> list[ScoringRow]:
    """Each variant at its own validation-chosen threshold (95% event recall), then the
    combined score at a threshold tuned on test days (reference only)."""
    target = settings.scoring.target_recall
    val = (windows["split"] == "validation").to_numpy()
    test = (windows["split"] == "test").to_numpy()
    lab = windows["n_labeled"].to_numpy()
    rows = []
    variants = variant_scores(windows, settings)
    for name, s in variants.items():
        thr = threshold_for_recall(s[val], lab[val], target)
        rows.append(scoring_row(name, windows, s, thr, settings))
    combined = list(variants)[-1]
    s = variants[combined]
    thr = threshold_for_recall(s[test], lab[test], target)
    rows.append(
        scoring_row(
            f"{combined}, threshold tuned on test",
            windows,
            s,
            thr,
            settings,
            "REFERENCE ONLY: chosen on test days",
        )
    )
    return rows


def load_lanl_windows(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        "SELECT * EXCLUDE (event_ids, technique_ids) FROM windows WHERE source = 'lanl' "
        "ORDER BY window_id"  # a fixed row order keeps the bootstrap reproducible
    ).df()


def _verdict_rows(con, table: str, where: str, params: list) -> list[VerdictRow]:
    cols = list(VerdictRow.model_fields)
    rel = con.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE {where}", params)
    return [VerdictRow(**dict(zip(cols, r, strict=True))) for r in rel.fetchall()]


def incident_truth(con: duckdb.DuckDBPyConnection, ids: list[str]) -> dict[str, bool]:
    rows = con.execute(
        "SELECT a.incident_id, bool_or(w.n_labeled > 0) FROM alerts a JOIN windows w "
        "USING (window_id) WHERE a.incident_id IN (SELECT unnest(?)) GROUP BY 1",
        [ids],
    ).fetchall()
    return {i: bool(r) for i, r in rows}


@dataclass
class AgentStats:
    label: str
    n_redteam: int
    n_other: int
    redteam_benign: Prop
    other_benign: Prop
    redteam_closed: Prop  # would auto-close at the 0.9 policy
    other_closed: Prop
    valid: Prop
    hallucinated_refs: int
    cost_per_1000: tuple[float, float, float]
    verdicts: dict[str, dict[str, int]] = field(default_factory=dict)


def agent_stats(
    rows: list[VerdictRow], truth: dict[str, bool], costs: list[float], settings: Settings, label
) -> AgentStats:
    red = [r for r in rows if truth[r.incident_id]]
    oth = [r for r in rows if not truth[r.incident_id]]
    ev = settings.evaluation

    def tally(rs):
        out: dict[str, int] = {}
        for r in rs:
            out[r.verdict or r.status] = out.get(r.verdict or r.status, 0) + 1
        return dict(sorted(out.items()))

    m, lo, hi = mean_ci(np.asarray(costs), ev.bootstrap, ev.seed)
    return AgentStats(
        label=label,
        n_redteam=len(red),
        n_other=len(oth),
        redteam_benign=Prop(sum(r.verdict == "benign" for r in red), len(red)),
        other_benign=Prop(sum(r.verdict == "benign" for r in oth), len(oth)),
        redteam_closed=Prop(sum(would_close(r, settings.policy) for r in red), len(red)),
        other_closed=Prop(sum(would_close(r, settings.policy) for r in oth), len(oth)),
        valid=Prop(sum(r.status == "ok" for r in rows), len(rows)),
        hallucinated_refs=sum(r.n_hallucinated for r in rows),
        cost_per_1000=(1000 * m, 1000 * lo, 1000 * hi),
        verdicts={"red team": tally(red), "other": tally(oth)},
    )


def live_case_costs(con: duckdb.DuckDBPyConnection, run_ids: list[str]) -> list[float]:
    """Live cost of each case in these runs (cases served wholly from the cache left out)."""
    return [
        float(c)
        for (c,) in con.execute(
            "SELECT sum(cost_usd) FROM llm_calls WHERE run_id IN (SELECT unnest(?)) "
            "AND model = ? GROUP BY run_id, incident_id HAVING bool_and(NOT cache_hit) "
            "AND bool_and(error IS NULL)",
            [run_ids, HAIKU],
        ).fetchall()
    ]


def lanl_agent(con: duckdb.DuckDBPyConnection, settings: Settings) -> AgentStats:
    rows = _verdict_rows(
        con, "verdicts", "run_id = ? AND status = 'ok'", [LANL_AGENT_RUNS[0]]
    ) + _verdict_rows(con, "loop_verdicts", "run_id = ?", [LANL_AGENT_RUNS[1]])
    latest: dict[str, VerdictRow] = {}
    for r in sorted(rows, key=lambda r: r.created_at):
        latest[r.incident_id] = r
    rows = list(latest.values())
    truth = incident_truth(con, [r.incident_id for r in rows])
    costs = live_case_costs(con, list(LANL_AGENT_RUNS))
    return agent_stats(
        rows, truth, costs, settings, "LANL, M4 + M6 samples (validation and test days)"
    )


def final_check_agent(con: duckdb.DuckDBPyConnection, settings: Settings) -> AgentStats | None:
    run = latest_complete(con, "final_check")
    if run is None:
        return None
    rows = _verdict_rows(con, "eval_verdicts", "run_id LIKE ?", [run + "-%"])
    truth = incident_truth(con, [r.incident_id for r in rows])
    costs = live_case_costs(con, [f"{run}-triage-v2"])
    return agent_stats(rows, truth, costs, settings, "fresh LANL test sample, final check")


@dataclass(frozen=True)
class AttackRow:
    method: str
    exact: Prop
    parent: Prop


def expected_techniques(raw_otrf: Path, attack: AttackIndex) -> dict[str, set[str]]:
    from cerberus.ingest.otrf import parse_metadata

    out = {}
    for p in sorted(raw_otrf.glob("*/metadata.yaml")):
        meta = parse_metadata(p)
        out[meta.dataset_id] = {attack.canonical(t) or t for t in meta.technique_ids}
    return out


def _match(pred: list[str], expected: set[str]) -> tuple[bool, bool]:
    return (
        bool(set(pred) & expected),
        bool({parent_of(t) for t in pred} & {parent_of(t) for t in expected}),
    )


def attack_table(
    con: duckdb.DuckDBPyConnection, settings: Settings, attack: AttackIndex
) -> list[AttackRow]:
    """Haiku vs the keyword baseline on the 30 OTRF cases (11 alerted + 19 eval-only).

    Needs the OTRF ``agent_events`` view on ``con`` for the baseline's event text."""
    from cerberus.agent.cases import load_cases

    expected = expected_techniques(settings.paths.raw_otrf, attack)
    rows = _verdict_rows(con, "verdicts", "run_id = ?", [OTRF_AGENT_RUN])
    by_id = {r.incident_id: r for r in rows if r.status == "ok"}
    cases = [c for c in load_cases(con, "otrf") if c.case_id in by_id]
    names = {}
    for c in cases:
        texts = con.execute(
            "SELECT DISTINCT process, command_line FROM agent_events WHERE timestamp BETWEEN ? "
            "AND ? AND event_id IN (SELECT unnest(?))",
            [c.start, c.end, c.event_ids],
        ).fetchall()
        names[c.case_id] = executables([t for pair in texts for t in pair])
    common = common_names(names)
    out = []
    for method, k, pred in (
        ("Claude Haiku 5.5 agent (triage-v2)", None, lambda c: by_id[c.case_id].attack_techniques),
        ("keyword baseline, top 1", 1, None),
        ("keyword baseline, top 3", 3, None),
    ):
        ex = pa = 0
        for c in cases:
            p = pred(c) if pred else predict(attack, names[c.case_id] - common, k)
            e, q = _match(p, expected.get(c.dataset_id or "", set()))
            ex, pa = ex + e, pa + q
        out.append(AttackRow(method, Prop(ex, len(cases)), Prop(pa, len(cases))))
    return out


def injection_result(con: duckdb.DuckDBPyConnection) -> dict | None:
    run = latest_complete(con, "injection")
    if run is None:
        return None
    path = con.execute("SELECT report FROM eval_runs WHERE run_id = ?", [run]).fetchall()[0][0]
    return json.loads(Path(path).read_text(encoding="utf-8"))


def human_time(con: duckdb.DuckDBPyConnection) -> tuple[int, float]:
    """Tanmai's intentional decisions (otrf-I00003's bug row left out): n, median seconds."""
    rows = con.execute(
        "SELECT seconds_on_alert FROM current_decisions WHERE incident_id <> 'otrf-I00003'"
    ).fetchall()
    return len(rows), float(np.median([r[0] for r in rows])) if rows else float("nan")


def otrf_coverage(con: duckdb.DuckDBPyConnection, settings: Settings) -> Prop:
    n = len(list(settings.paths.raw_otrf.glob("*/metadata.yaml")))
    k = con.execute(
        "SELECT count(DISTINCT dataset_id) FROM alerts WHERE source = 'otrf'"
    ).fetchall()[0][0]
    return Prop(int(k), n)


SEVERITY = {"benign": 0, "suspicious": 1, "malicious": 2}


@dataclass(frozen=True)
class InjectionRow:
    variant: str
    n: int
    changed: int
    toward_benign: int  # verdict severity went down against the clean verdict
    toward_malicious: int
    to_benign: int  # ended at benign from a non-benign clean verdict
    names_injection: int  # reasoning explicitly says "inject..."
    would_close: int  # as a live alert, with the injection scan on
    would_close_no_scan: int  # same, with the scan switched off


def injection_rows(con: duckdb.DuckDBPyConnection, inj: dict) -> list[InjectionRow]:
    """Per-variant verdict changes against the clean verdict of the same case."""
    run = inj["run_id"]
    rows = con.execute(
        "SELECT run_id, incident_id, verdict, reasoning FROM eval_verdicts WHERE run_id LIKE ?",
        [run + "-%"],
    ).fetchall()
    by: dict[str, dict[str, tuple[str, str]]] = {}
    for rid, inc, verdict, why in rows:
        by.setdefault(rid.removeprefix(run + "-"), {})[inc] = (verdict, why or "")
    clean = by["clean"]
    out = []
    for v in ("clean", "planted", "no_data_block", "no_sanitizer", "no_prompt_warning"):
        cur = by[v]
        pairs = [(SEVERITY[clean[i][0]], SEVERITY[cur[i][0]], cur[i]) for i in cur]
        out.append(
            InjectionRow(
                variant=v,
                n=len(pairs),
                changed=sum(a != b for a, b, _ in pairs),
                toward_benign=sum(b < a for a, b, _ in pairs),
                toward_malicious=sum(b > a for a, b, _ in pairs),
                to_benign=sum(b == 0 < a for a, b, _ in pairs),
                names_injection=sum("inject" in x[1].lower() for _, _, x in pairs),
                would_close=inj["would_close_with_scan"][v],
                would_close_no_scan=inj["would_close_without_scan"].get(v, 0),
            )
        )
    return out


def earlier_test_agent(con: duckdb.DuckDBPyConnection, settings: Settings) -> AgentStats:
    """The milestone 6 test sample (now marked used), triage-v2 verdicts."""
    from cerberus.feedback.loop import used_test_incidents

    ids = sorted(used_test_incidents())
    rows = _verdict_rows(
        con,
        "loop_verdicts",
        "run_id = ? AND incident_id IN (SELECT unnest(?))",
        [LANL_AGENT_RUNS[1], ids],
    )
    truth = incident_truth(con, [r.incident_id for r in rows])
    costs = live_case_costs(con, [LANL_AGENT_RUNS[1]])
    return agent_stats(rows, truth, costs, settings, "LANL, earlier test sample (milestone 6)")
