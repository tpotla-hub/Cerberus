"""Retune from the decision log (design, "Retuning from the log"), validation days only.

1. **Allowlist.** Simulated decisions that end ``benign`` with ``known_admin_task``
   become (user, dst_host) allowlist entries, never whole users (Tanmai, 2026-12-26: LANL's
   red team works from real users' accounts). An entry is active from the day after the
   incident it came from. A window is suppressed only when *every* one of its events is
   on an active pair. Change from the design: the allowlist suppresses windows before
   thresholding instead of refitting the baselines, so the fitted models stay as they
   were in M2 and the red-team denominator never changes (a suppressed red-team window
   counts as a miss).
2. **Confidence threshold.** Re-fitted to the lowest value on a 0.01 grid at which no
   red-team incident in the validation sample would auto-close. Reported as a separate
   comparison; the policy default stays 0.9 (Tanmai, 2026-12-26).
3. **Worked examples.** A few corrected (overridden) validation incidents become worked
   examples for the triage-v3 prompt. Their log text is untrusted: text fields are run
   through the injection scan (an example with any hit is dropped) and ``clean()``, the
   block is wrapped with ``data_block`` like live alerts, and user and host names are left
   out entirely, so an example teaches a pattern, not an identity.
4. **Score threshold.** Swept again on validation for 95% event recall, with the
   allowlist applied.

Only rows with ``is_simulated`` feed the retune; Tanmai's own decisions are evaluation
only (decision D, 2026-12-26).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from cerberus.agent.cases import _features
from cerberus.agent.sanitize import clean, data_block, injection_hits
from cerberus.agent.triage import VerdictRow
from cerberus.config import FeedbackConfig, PolicyConfig
from cerberus.feedback.simulate import KNOWN_ADMIN, day_of, incident_info, incident_pairs
from cerberus.policy.autoclose import PolicyInput, decide
from cerberus.queue.store import AnalystDecision
from cerberus.scoring.combine import AtThreshold, evaluate_at, threshold_for_recall


@dataclass(frozen=True)
class AllowEntry:
    user: str
    dst_host: str
    learned_day: int  # active on later days only
    incident_id: str


def _check_validation(decisions: list[AnalystDecision], info: dict, last_day: int) -> None:
    late = [d.incident_id for d in decisions if day_of(info[d.incident_id]["end"]) > last_day]
    if late:
        raise ValueError(f"retune uses validation days only; these end later: {late}")


def build_allowlist(
    con: duckdb.DuckDBPyConnection, decisions: list[AnalystDecision], validation_end_day: int
) -> list[AllowEntry]:
    picked = [
        d
        for d in decisions
        if d.is_simulated and d.final_verdict == "benign" and d.reason_code == KNOWN_ADMIN
    ]
    info = incident_info(con, [d.incident_id for d in picked])
    _check_validation(picked, info, validation_end_day)
    out: dict[tuple[str, str], AllowEntry] = {}
    for d in sorted(picked, key=lambda d: info[d.incident_id]["end"]):
        day = day_of(info[d.incident_id]["end"])
        for u, h in sorted(incident_pairs(con, info[d.incident_id])):
            if u is not None and h is not None and (u, h) not in out:
                out[(u, h)] = AllowEntry(u, h, day, d.incident_id)
    return list(out.values())


def suppressed_windows(
    con: duckdb.DuckDBPyConnection, source: str, allowlist: list[AllowEntry]
) -> set[str]:
    """IDs of non-baseline windows whose every event is on a pair active that day."""
    if not allowlist:
        return set()
    al = pd.DataFrame([e.__dict__ for e in allowlist])
    con.register("_allow", al)
    try:
        rows = con.execute(
            """
            WITH w AS (
                SELECT window_id, "user", window_start, window_end, unnest(event_ids) AS eid
                FROM windows
                WHERE source = ? AND split <> 'baseline'
                  AND "user" IN (SELECT "user" FROM _allow)
            ),
            e AS (
                SELECT event_id, "user", dst_host, timestamp FROM events
                WHERE "user" IN (SELECT "user" FROM _allow)
            )
            SELECT w.window_id,
                   bool_and(a."user" IS NOT NULL) AS covered
            FROM w JOIN e ON e.event_id = w.eid
                AND e.timestamp >= w.window_start AND e.timestamp < w.window_end
            LEFT JOIN _allow a ON a."user" = e."user" AND a.dst_host = e.dst_host
                AND a.learned_day < floor(epoch(w.window_start) / 86400)
            GROUP BY 1
            """,
            [source],
        ).fetchall()
    finally:
        con.unregister("_allow")
    return {w for w, covered in rows if covered}


def scores_with_suppression(windows: pd.DataFrame, suppressed: set[str]) -> np.ndarray:
    """Anomaly scores with suppressed windows set to -inf (never alerted, still counted)."""
    s = windows["anomaly_score"].to_numpy(dtype="float64").copy()
    s[windows["window_id"].isin(suppressed).to_numpy()] = -np.inf
    return s


@dataclass(frozen=True)
class Sweep:
    threshold: float
    validation: AtThreshold
    test: AtThreshold


def sweep_threshold(windows: pd.DataFrame, scores: np.ndarray, target: float) -> Sweep:
    """The highest threshold reaching ``target`` event recall on validation, applied to test."""
    val = (windows["split"] == "validation").to_numpy()
    test = (windows["split"] == "test").to_numpy()
    lab = windows["n_labeled"].to_numpy()
    thr = threshold_for_recall(scores[val], lab[val], target)
    if not np.isfinite(thr):
        raise ValueError("the allowlist suppresses too many red-team windows to reach the target")
    return Sweep(
        thr, evaluate_at(scores[val], lab[val], thr), evaluate_at(scores[test], lab[test], thr)
    )


def policy_input(row: VerdictRow) -> PolicyInput:
    return PolicyInput(
        incident_id=row.incident_id,
        status=row.status,
        verdict=row.verdict,
        confidence=row.confidence,
        techniques=tuple(row.attack_techniques),
        n_hallucinated=row.n_hallucinated,
        risk_signals=tuple(row.risk_signals),
        eval_only=row.eval_only,
    )


def would_close(row: VerdictRow, policy: PolicyConfig, threshold: float | None = None) -> bool:
    cfg = (
        policy
        if threshold is None
        else policy.model_copy(update={"confidence_threshold": threshold})
    )
    return decide(policy_input(row), cfg).would_auto_close


@dataclass(frozen=True)
class ConfidenceRefit:
    threshold: float | None  # None: no grid value keeps every red-team incident open
    grid_min: float
    n_cases: int
    n_redteam: int
    redteam_benign_conf: tuple[float, ...]  # confidences of red-team cases the agent called benign
    would_close_default: int  # validation cases that would auto-close at the policy default
    would_close_refit: int


def refit_confidence(
    rows: list[VerdictRow], truth: dict[str, bool], policy: PolicyConfig, grid_min: float
) -> ConfidenceRefit:
    grid = [round(x, 2) for x in np.arange(grid_min, 0.995, 0.01)]
    red = [r for r in rows if truth.get(r.incident_id)]
    best = None
    for t in grid:  # lowest first: the most auto-closing that still closes no attack
        if not any(would_close(r, policy, t) for r in red):
            best = t
            break
    return ConfidenceRefit(
        threshold=best,
        grid_min=grid_min,
        n_cases=len(rows),
        n_redteam=len(red),
        redteam_benign_conf=tuple(
            sorted(r.confidence for r in red if r.verdict == "benign" and r.confidence is not None)
        ),
        would_close_default=sum(would_close(r, policy) for r in rows),
        would_close_refit=0 if best is None else sum(would_close(r, policy, best) for r in rows),
    )


@dataclass(frozen=True)
class Agreement:
    threshold: float
    n: int  # would-auto-close cases with a simulated decision (the most recent ones, capped)
    agreed: int  # of those, the analyst's final verdict was benign
    window: int
    rate_needed: float

    @property
    def met(self) -> bool:
        return self.n >= self.window and self.agreed / self.n >= self.rate_needed


def agreement(
    rows: list[VerdictRow],
    decisions: list[AnalystDecision],
    policy: PolicyConfig,
    threshold: float,
    cfg: FeedbackConfig,
) -> Agreement:
    """The design's shadow-mode gate: analysts agree with would-auto-close labels at a rate."""
    final = {d.verdict_id: d for d in decisions}
    hits = sorted(
        (
            final[r.verdict_id]
            for r in rows
            if r.verdict_id in final and would_close(r, policy, threshold)
        ),
        key=lambda d: d.decided_at,
    )[-cfg.agreement_window :]
    return Agreement(
        threshold,
        len(hits),
        sum(d.final_verdict == "benign" for d in hits),
        cfg.agreement_window,
        cfg.agreement_rate,
    )


@dataclass
class Example:
    incident_id: str  # harness only; never in the prompt
    payload: dict


def _example_payload(con: duckdb.DuckDBPyConnection, d: AnalystDecision, info: dict) -> dict | None:
    top = con.execute(
        "SELECT w.* FROM windows w JOIN alerts a USING (window_id) WHERE a.incident_id = ? "
        "ORDER BY w.anomaly_score DESC, w.window_start LIMIT 1",
        [d.incident_id],
    ).df()
    if top.empty:
        return None
    w = top.iloc[0].to_dict()
    types = con.execute(
        "SELECT event_type, count(*) FROM agent_events WHERE timestamp BETWEEN ? AND ? "
        "AND event_id IN (SELECT unnest(?)) GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT 5",
        [info["start"], info["end"], list(info["event_ids"])],
    ).fetchall()
    top_features = [] if w.get("top_features") is None else [str(f) for f in w["top_features"]]
    texts = [t for t, _ in types] + top_features
    if injection_hits(texts):
        return None  # untrusted text that tries to instruct: never used as an example
    n_windows = con.execute(
        "SELECT count(*) FROM alerts WHERE incident_id = ?", [d.incident_id]
    ).fetchall()[0][0]
    return {
        "incident": {
            "n_windows": int(n_windows),
            "n_events": int(info["n_events"]),
            "max_anomaly_score": round(float(w["anomaly_score"]), 3),
            "top_features": [clean(f, 60) for f in top_features],
            "window_features": _features(w),
            "event_types": [{"type": clean(t, 60), "n": int(n)} for t, n in types],
        },
        "agent_verdict": d.agent_verdict,
        "analyst_verdict": d.final_verdict,
        "analyst_reason": d.reason_code,
    }


def select_examples(
    con: duckdb.DuckDBPyConnection,
    decisions: list[AnalystDecision],
    n: int,
    seed: int,
    validation_end_day: int,
) -> list[Example]:
    """Up to ``n`` corrected validation incidents, alternating corrections to malicious and
    to benign (LANL has no technique labels, so the design's "by tactic" choice becomes
    "by direction of the correction")."""
    corrected = [d for d in decisions if d.is_simulated and d.action == "override"]
    info = incident_info(con, [d.incident_id for d in corrected])
    _check_validation(corrected, info, validation_end_day)
    groups = {}
    for verdict in ("malicious", "benign"):
        g = sorted(
            (d for d in corrected if d.final_verdict == verdict), key=lambda d: d.incident_id
        )
        random.Random(f"{seed}:{verdict}").shuffle(g)
        groups[verdict] = g
    out: list[Example] = []
    while len(out) < n and any(groups.values()):
        for verdict in ("malicious", "benign"):
            while groups[verdict] and len(out) < n:
                d = groups[verdict].pop(0)
                payload = _example_payload(con, d, info[d.incident_id])
                if payload is not None:
                    out.append(Example(d.incident_id, payload))
                    break
    return out


def examples_block(examples: list[Example]) -> str | None:
    if not examples:
        return None
    return data_block([{"example": i, **e.payload} for i, e in enumerate(examples, 1)])


@dataclass
class Retune:
    allowlist: list[AllowEntry]
    suppressed: set[str]
    before: Sweep
    after: Sweep
    confidence: ConfidenceRefit
    agreement_default: Agreement
    agreement_refit: Agreement | None
    examples: list[Example] = field(default_factory=list)

    @property
    def examples_text(self) -> str | None:
        return examples_block(self.examples)


def load_windows(con: duckdb.DuckDBPyConnection, source: str) -> pd.DataFrame:
    return con.execute(
        'SELECT window_id, "user", window_start, window_end, split, anomaly_score, n_labeled '
        "FROM windows WHERE source = ? ORDER BY window_id",
        [source],
    ).df()


def retune(
    con: duckdb.DuckDBPyConnection,
    source: str,
    windows: pd.DataFrame,
    val_rows: list[VerdictRow],
    decisions: list[AnalystDecision],
    truth: dict[str, bool],
    policy: PolicyConfig,
    cfg: FeedbackConfig,
    target_recall: float,
    validation_end_day: int,
) -> Retune:
    sim = [d for d in decisions if d.is_simulated]
    allow = build_allowlist(con, sim, validation_end_day)
    supp = suppressed_windows(con, source, allow)
    before = sweep_threshold(
        windows, windows["anomaly_score"].to_numpy(dtype="float64"), target_recall
    )
    after = sweep_threshold(windows, scores_with_suppression(windows, supp), target_recall)
    conf = refit_confidence(val_rows, truth, policy, cfg.confidence_grid_min)
    return Retune(
        allowlist=allow,
        suppressed=supp,
        before=before,
        after=after,
        confidence=conf,
        agreement_default=agreement(val_rows, sim, policy, policy.confidence_threshold, cfg),
        agreement_refit=None
        if conf.threshold is None
        else agreement(val_rows, sim, policy, conf.threshold, cfg),
        examples=select_examples(con, sim, cfg.n_examples, cfg.seed, validation_end_day),
    )
