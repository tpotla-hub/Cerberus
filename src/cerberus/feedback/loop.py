"""One full feedback loop on LANL: score, agent, policy, simulated decisions, retune, score again.

* **Score.** The M2 scores in the ``windows`` table, unchanged (no refit).
* **Agent + policy, before.** triage-v2 on a fixed seeded sample of validation-day and
  test-day incidents. The sample reuses incidents that already have a Haiku triage-v2
  verdict, so their calls come from the disk cache at no cost.
* **Simulated decisions** on the validation-day sample only (cerberus.feedback.simulate).
* **Retune** from those decisions (cerberus.feedback.retune).
* **Score again + agent after.** The allowlist and the re-swept threshold applied to every
  window, and triage-v3 (worked examples) on the same test-day sample.

Every metric is measured on test days. Loop verdicts go to ``loop_verdicts``, never to
``verdicts``, so the analyst queue is untouched. The simulated analyst answers from the
labels: every number downstream of it is a best case, not what a real analyst would give.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

import duckdb
import numpy as np
import pandas as pd

from cerberus.agent.attack import AttackIndex
from cerberus.agent.cases import load_cases
from cerberus.agent.llm import LLMGateway
from cerberus.agent.loop import PROMPT_VERSION, PROMPT_VERSION_EXAMPLES
from cerberus.agent.triage import VerdictRow, triage
from cerberus.config import REPO_ROOT, Settings
from cerberus.feedback.retune import Retune, load_windows, retune, would_close
from cerberus.feedback.simulate import day_of, incident_truth, seconds_on, simulate
from cerberus.queue.store import AnalystDecision

LOOP_TABLE = "loop_verdicts"
# Test incidents already used for a before/after comparison; never sampled again for test.
USED_TEST_FILE = REPO_ROOT / "config" / "used_test_incidents.txt"
BUG_ROWS = ("otrf-I00003",)  # its current human row came from the post-save navigation bug


@dataclass(frozen=True)
class Sample:
    validation: list[str]
    test: list[str]
    reused: frozenset[str]  # incidents with an earlier verdict of the same model and prompt
    pools: dict[str, int]  # stratum -> pool size


def incident_strata(
    con: duckdb.DuckDBPyConnection, source: str, validation_end_day: int
) -> dict[str, tuple[str, bool]]:
    """incident_id -> (validation | test | boundary, red-team). Labels: harness only.

    Validation incidents lie wholly on validation days; test incidents start on a test day;
    the few that span the boundary are left out of both samples.
    """
    inc = con.execute(
        'SELECT incident_id, start, "end" FROM incidents WHERE source = ?', [source]
    ).fetchall()
    truth = incident_truth(con, [i for i, _, _ in inc])
    out = {}
    for i, start, end in inc:
        if day_of(start) > validation_end_day:
            split = "test"
        elif day_of(end) <= validation_end_day:
            split = "validation"
        else:
            split = "boundary"
        out[i] = (split, truth.get(i, False))
    return out


def earlier_verdicts(con: duckdb.DuckDBPyConnection, source: str, model: str) -> set[str]:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "verdicts" not in tables:
        return set()
    return {
        i
        for (i,) in con.execute(
            "SELECT DISTINCT incident_id FROM verdicts WHERE source = ? AND model = ? "
            "AND prompt_version = ? AND status = 'ok' AND NOT eval_only",
            [source, model, PROMPT_VERSION],
        ).fetchall()
    }


def used_test_incidents(path=USED_TEST_FILE) -> frozenset[str]:
    """IDs listed in config/used_test_incidents.txt (comments and blank lines skipped)."""
    if not path.exists():
        return frozenset()
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#"))


def choose_sample(
    strata: dict[str, tuple[str, bool]],
    reuse: set[str],
    sizes: dict[tuple[str, bool], int],
    seed: int,
    used_test: frozenset[str] = frozenset(),
) -> Sample:
    """Per (split, red-team) stratum: incidents with an earlier verdict first, then a seeded
    random fill from the rest of the pool."""
    picked: dict[str, list[str]] = {"validation": [], "test": []}
    pools = {}
    for (split, red), n in sizes.items():
        pool = sorted(
            i
            for i, s in strata.items()
            if s == (split, red) and not (split == "test" and i in used_test)
        )
        pools[f"{split}:{'redteam' if red else 'other'}"] = len(pool)
        old = [i for i in pool if i in reuse][:n]
        rest = [i for i in pool if i not in set(old)]
        k = min(n - len(old), len(rest))
        fill = random.Random(f"{seed}:{split}:{red}").sample(rest, k) if k > 0 else []
        picked[split] += old + fill
    return Sample(
        sorted(picked["validation"]),
        sorted(picked["test"]),
        frozenset(i for ids in picked.values() for i in ids if i in reuse),
        pools,
    )


def sample_sizes(settings: Settings) -> dict[tuple[str, bool], int]:
    f = settings.feedback
    return {
        ("validation", True): f.n_val_redteam,
        ("validation", False): f.n_val_other,
        ("test", True): f.n_test_redteam,
        ("test", False): f.n_test_other,
    }


def group_incidents(
    alerted: pd.DataFrame, window_seconds: int, max_gap_windows: int
) -> list[tuple[int, bool]]:
    """(n windows, holds a red-team event) per incident, with build_alerts' grouping rule
    (same user; next window starts at most ``max_gap_windows`` windows after the last ends)."""
    df = alerted.sort_values(["user", "window_start"])
    gap = pd.Timedelta(seconds=window_seconds * max_gap_windows)
    out: list[list] = []
    prev = None
    for r in df.itertuples():
        if prev is None or r.user != prev[0] or r.window_start - prev[1] > gap:
            out.append([0, False])
        out[-1][0] += 1
        out[-1][1] = out[-1][1] or r.n_labeled > 0
        prev = (r.user, r.window_end)
    return [(n, bool(lab)) for n, lab in out]


@dataclass(frozen=True)
class ScoreStats:
    threshold: float
    recall: float
    caught: int
    labeled: int
    alerts: int
    fp_alerts: int
    windows: int
    incidents: int
    fp_incidents: int


def score_stats(
    windows: pd.DataFrame, scores: np.ndarray, threshold: float, split: str, settings: Settings
) -> ScoreStats:
    m = (windows["split"] == split).to_numpy()
    w, s = windows[m], scores[m]
    hit = s >= threshold
    lab = w["n_labeled"].to_numpy()
    inc = group_incidents(
        w[hit], settings.features.window_seconds, settings.scoring.max_gap_windows
    )
    return ScoreStats(
        threshold=float(threshold),
        recall=float(lab[hit].sum() / lab.sum()) if lab.sum() else float("nan"),
        caught=int(lab[hit].sum()),
        labeled=int(lab.sum()),
        alerts=int(hit.sum()),
        fp_alerts=int((hit & (lab == 0)).sum()),
        windows=int(m.sum()),
        incidents=len(inc),
        fp_incidents=sum(not red for _, red in inc),
    )


@dataclass(frozen=True)
class Funnel:
    """One stage of the test-sample funnel."""

    name: str
    n_redteam: int
    n_other: int
    dropped_by_scoring: tuple[int, int]  # (red-team, other) no longer alerted after the retune
    would_close: tuple[int, int]  # (red-team, other) the policy would auto-close
    reach_analyst: tuple[int, int]  # (red-team, other) still reaching a person
    verdicts: dict[str, int]
    valid: int


def funnel(
    name: str,
    rows: list[VerdictRow],
    truth: dict[str, bool],
    alerted: dict[str, bool],
    settings: Settings,
    threshold: float | None = None,
) -> Funnel:
    """``alerted``: incident -> still alerted after scoring (all True before the retune).
    Shadow mode is set aside here: "would close" counts what auto-close would remove."""

    def pair(pred) -> tuple[int, int]:
        return (
            sum(1 for r in rows if truth[r.incident_id] and pred(r)),
            sum(1 for r in rows if not truth[r.incident_id] and pred(r)),
        )

    closes = {
        r.incident_id: alerted[r.incident_id] and would_close(r, settings.policy, threshold)
        for r in rows
    }
    verdicts: dict[str, int] = {}
    for r in rows:
        key = r.verdict if r.status == "ok" else f"no verdict ({r.status})"
        verdicts[key] = verdicts.get(key, 0) + 1
    return Funnel(
        name=name,
        n_redteam=sum(truth[r.incident_id] for r in rows),
        n_other=sum(not truth[r.incident_id] for r in rows),
        dropped_by_scoring=pair(lambda r: not alerted[r.incident_id]),
        would_close=pair(lambda r: closes[r.incident_id]),
        reach_analyst=pair(lambda r: alerted[r.incident_id] and not closes[r.incident_id]),
        verdicts=dict(sorted(verdicts.items())),
        valid=sum(r.status == "ok" for r in rows),
    )


def still_alerted(
    con: duckdb.DuckDBPyConnection, ids: list[str], scores: pd.Series, threshold: float
) -> dict[str, bool]:
    """incident -> any of its windows still at or above ``threshold`` (suppressed = -inf)."""
    rows = con.execute(
        "SELECT incident_id, window_id FROM alerts WHERE incident_id IN (SELECT unnest(?))",
        [ids],
    ).fetchall()
    out = dict.fromkeys(ids, False)
    for inc, win in rows:
        out[inc] = out[inc] or bool(scores.get(win, -np.inf) >= threshold)
    return out


@dataclass(frozen=True)
class HumanCheck:
    """Tanmai's decisions, evaluation only (never fed to the retune)."""

    n: int
    lanl: int
    lanl_redteam: int
    redteam_cleared_benign: list[str]
    other_cleared_benign: int
    other_kept_or_escalated: int
    excluded: tuple[str, ...]


def human_check(con: duckdb.DuckDBPyConnection, source: str) -> HumanCheck:
    has_view = con.execute(
        "SELECT count(*) FROM duckdb_views() WHERE view_name = 'current_decisions'"
    ).fetchall()[0][0]
    if not has_view:
        return HumanCheck(0, 0, 0, [], 0, 0, BUG_ROWS)
    rows = con.execute(
        "SELECT incident_id, source, final_verdict FROM current_decisions "
        "WHERE incident_id NOT IN (SELECT unnest(?)) ORDER BY incident_id",
        [list(BUG_ROWS)],
    ).fetchall()
    lanl = [(i, f) for i, s, f in rows if s == source]
    truth = incident_truth(con, [i for i, _ in lanl])
    red = [(i, f) for i, f in lanl if truth.get(i)]
    other = [(i, f) for i, f in lanl if not truth.get(i)]
    return HumanCheck(
        n=len(rows),
        lanl=len(lanl),
        lanl_redteam=len(red),
        redteam_cleared_benign=[i for i, f in red if f == "benign"],
        other_cleared_benign=sum(f == "benign" for _, f in other),
        other_kept_or_escalated=sum(f != "benign" for _, f in other),
        excluded=BUG_ROWS,
    )


@dataclass
class LoopResult:
    sample: Sample
    val_rows: list[VerdictRow]
    test_before: list[VerdictRow]
    test_after: list[VerdictRow]
    decisions: list[AnalystDecision]
    retune: Retune
    scoring_before: ScoreStats
    scoring_after: ScoreStats
    funnels: list[Funnel]
    sim_seconds: tuple[float, float]  # mean simulated seconds with and without a summary
    human: HumanCheck
    gateways: list[LLMGateway] = field(default_factory=list)


GatewayFactory = Callable[[str, float], LLMGateway]  # (prompt version, budget) -> gateway
RUNS_TABLE = "loop_runs"  # one row per loop run that finished with every verdict valid


class IncompleteRun(RuntimeError):
    """Some case has no valid verdict, so the loop stops before anything uses the verdicts."""

    def __init__(self, phase: str, rows: list[VerdictRow]) -> None:
        self.phase = phase
        self.missing = [(r.incident_id, r.status, r.error) for r in rows]
        super().__init__(
            f"{len(rows)} case(s) in {phase} have no valid verdict: "
            + ", ".join(f"{i} ({st})" for i, st, _ in self.missing)
        )


def require_valid(phase: str, rows: list[VerdictRow]) -> None:
    bad = [r for r in rows if r.status != "ok"]
    if bad:
        raise IncompleteRun(phase, bad)


def base_run_id(gateway_run_id: str) -> str:
    """``loop-20261227T181044-triage-v2`` -> ``loop-20261227T181044``."""
    return gateway_run_id.split("-triage-")[0]


def mark_complete(con: duckdb.DuckDBPyConnection, run_id: str, report: str | None) -> None:
    con.execute(
        f"CREATE TABLE IF NOT EXISTS {RUNS_TABLE} "
        "(run_id VARCHAR PRIMARY KEY, completed_at TIMESTAMP NOT NULL, report VARCHAR)"
    )
    con.execute(
        f"INSERT OR REPLACE INTO {RUNS_TABLE} VALUES (?, now()::TIMESTAMP, ?)", [run_id, report]
    )


def is_complete(con: duckdb.DuckDBPyConnection, run_id: str) -> bool:
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if RUNS_TABLE not in tables:
        return False
    return bool(
        con.execute(
            f"SELECT 1 FROM {RUNS_TABLE} WHERE run_id = ?", [base_run_id(run_id)]
        ).fetchall()
    )


def run_loop(
    con: duckdb.DuckDBPyConnection,
    settings: Settings,
    attack: AttackIndex,
    make_llm: GatewayFactory,
    decided_at,
    source: str = "lanl",
    table: str | None = LOOP_TABLE,
    write_decisions: bool = True,
    progress=None,
    strict: bool = True,
    exclude_used_test: bool = True,
) -> LoopResult:
    """Run the whole loop. ``table=None`` and ``write_decisions=False`` write nothing (dry run).

    ``strict`` (every real run): if any case has no valid verdict, raise IncompleteRun
    before the simulated analyst (triage-v2) or before the report (triage-v3), so nothing
    downstream is computed from error rows. An LLMAuthError (401/403) from the gateway is
    not caught here: it stops the run at the first rejected call. Plan mode passes
    ``strict=False``, because there every uncached case is an expected "needs a live call".
    """
    fb, sc = settings.feedback, settings.scoring
    end_day = sc.validation_end_day
    if end_day is None:
        raise ValueError("scoring.validation_end_day must be set for the loop")
    strata = incident_strata(con, source, end_day)
    sample = choose_sample(
        strata,
        earlier_verdicts(con, source, fb.model),
        sample_sizes(settings),
        fb.seed,
        used_test_incidents() if exclude_used_test else frozenset(),
    )
    truth = {i: strata[i][1] for i in sample.validation + sample.test}

    def phase(ids: list[str], llm: LLMGateway, examples: str | None, label: str):
        cases = load_cases(con, source, ids)
        return triage(
            con,
            cases,
            llm,
            attack,
            settings,
            progress=(lambda i, n, r: progress(label, i, n, r)) if progress else None,
            examples=examples,
            table=table,
        )

    # 1-2. Agent + policy before (triage-v2), validation and test samples, one budget.
    budget = max(0.0, fb.budget_usd - loop_spent(con)) if table else fb.budget_usd
    llm_v2 = make_llm(PROMPT_VERSION, budget)
    val_rows = phase(sample.validation, llm_v2, None, "v2 validation")
    test_before = phase(sample.test, llm_v2, None, "v2 test")
    if strict:
        require_valid("triage-v2", val_rows + test_before)

    # 3. Simulated analyst on validation only.
    decisions = simulate(con, val_rows, fb, decided_at, write=write_decisions)

    # 4. Retune.
    windows = load_windows(con, source)
    rt = retune(
        con,
        source,
        windows,
        val_rows,
        decisions,
        truth,
        settings.policy,
        fb,
        sc.target_recall,
        end_day,
    )

    # 5. Score again, then the agent after (triage-v3) on the same test sample.
    llm_v3 = make_llm(PROMPT_VERSION_EXAMPLES, max(0.0, budget - llm_v2.spent_usd))
    test_after = phase(sample.test, llm_v3, rt.examples_text, "v3 test")
    if strict:
        require_valid("triage-v3", test_after)

    raw = windows["anomaly_score"].to_numpy(dtype="float64")
    supp_scores = np.where(windows["window_id"].isin(rt.suppressed), -np.inf, raw)
    by_window = pd.Series(supp_scores, index=windows["window_id"])
    raw_by_window = pd.Series(raw, index=windows["window_id"])
    # Before: the M2 threshold re-derived on validation (equal to the stored alerts' one).
    alerted_before = still_alerted(con, sample.test, raw_by_window, rt.before.threshold)
    alerted_after = still_alerted(con, sample.test, by_window, rt.after.threshold)
    funnels = [
        funnel("before: v2, conf 0.9", test_before, truth, alerted_before, settings),
        funnel("after: retune + v3, conf 0.9", test_after, truth, alerted_after, settings),
    ]
    if rt.confidence.threshold is not None:
        funnels.append(
            funnel(
                f"after: retune + v3, conf {rt.confidence.threshold:.2f} (refit)",
                test_after,
                truth,
                alerted_after,
                settings,
                rt.confidence.threshold,
            )
        )
    n_events = dict(
        con.execute(
            "SELECT incident_id, n_events FROM incidents WHERE incident_id IN (SELECT unnest(?))",
            [sample.validation],
        ).fetchall()
    )
    with_s = [d.seconds_on_alert for d in decisions]
    without = [seconds_on(int(n_events[d.incident_id]), False, fb) for d in decisions]
    return LoopResult(
        sample=sample,
        val_rows=val_rows,
        test_before=test_before,
        test_after=test_after,
        decisions=decisions,
        retune=rt,
        scoring_before=score_stats(windows, raw, rt.before.threshold, "test", settings),
        scoring_after=score_stats(windows, supp_scores, rt.after.threshold, "test", settings),
        funnels=funnels,
        sim_seconds=(
            float(np.mean(with_s)) if with_s else float("nan"),
            float(np.mean(without)) if without else float("nan"),
        ),
        human=human_check(con, source),
        gateways=[llm_v2, llm_v3],
    )


def loop_spent(con: duckdb.DuckDBPyConnection) -> float:
    """Dollars already spent by earlier loop runs (live calls logged in ``llm_calls``).

    The loop's cap covers every loop run together, so a resumed run gets only what is left.
    """
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "llm_calls" not in tables:
        return 0.0
    return float(
        con.execute(
            "SELECT coalesce(sum(cost_usd), 0) FROM llm_calls WHERE run_id LIKE 'loop-%'"
        ).fetchall()[0][0]
    )


def load_loop_rows(
    con: duckdb.DuckDBPyConnection, run_id: str, incident_ids: list[str] | None = None
) -> list[VerdictRow]:
    """Valid stored loop verdicts of one gateway run (e.g. ``loop-...-triage-v2``).

    Only runs marked complete in ``loop_runs`` count, and error rows are left out, so a
    failed run (such as loop-20261227T181044, every live call a 401) is never used.
    """
    if not is_complete(con, run_id):
        raise ValueError(f"loop run {base_run_id(run_id)} did not complete; rerun run_loop.py")
    rel = con.execute(
        f"SELECT * FROM {LOOP_TABLE} WHERE run_id = ? AND status = 'ok' ORDER BY incident_id",
        [run_id],
    )
    cols = [d[0] for d in rel.description]
    rows = [VerdictRow(**dict(zip(cols, r, strict=True))) for r in rel.fetchall()]
    return rows if incident_ids is None else [r for r in rows if r.incident_id in set(incident_ids)]


def validation_ids(
    con: duckdb.DuckDBPyConnection, rows: list[VerdictRow], source: str, end_day: int
) -> list[str]:
    strata = incident_strata(con, source, end_day)
    return [r.incident_id for r in rows if strata.get(r.incident_id, ("",))[0] == "validation"]


def load_simulated(con: duckdb.DuckDBPyConnection, run_id: str) -> list[AnalystDecision]:
    """Simulated decisions of a completed run only (a failed run's rows are ignored)."""
    if not is_complete(con, run_id):
        raise ValueError(f"loop run {base_run_id(run_id)} did not complete; rerun run_loop.py")
    rel = con.execute("SELECT * FROM simulated_decisions WHERE run_id = ?", [run_id])
    cols = [d[0] for d in rel.description]
    return [AnalystDecision(**dict(zip(cols, r, strict=True))) for r in rel.fetchall()]
