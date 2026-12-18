"""The auto-close policy: plain code, no LLM. The model only suggests; this decides.

An incident is auto-closed only when every condition holds:

1. the agent produced a valid verdict (no error, refusal, budget stop or bad output),
2. the verdict is ``benign``,
3. its confidence is at or above ``policy.confidence_threshold``,
4. no ATT&CK technique is mapped,
5. no cited event was hallucinated (every citation was shown to the model),
6. no high-risk signal: new host together with failures, an injection flag, an
   anomaly score at or above the ceiling, or a privileged account.

Everything else goes to the analyst queue. Two safety nets sit on top: in shadow mode
(the default) a would-auto-close incident is labeled as such but still queued, and a
seeded audit sample of would-auto-close incidents is always queued. Eval-only cases
are never queued and never closed.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from cerberus.config import PolicyConfig

POLICY_VERSION = "autoclose-v1"  # recorded with each analyst decision

AUTO_CLOSE = "auto_close"
QUEUE = "queue"
EVAL_ONLY = "eval_only"


@dataclass(frozen=True)
class PolicyInput:
    incident_id: str
    status: str  # agent status: ok | invalid | refused | error | budget_stop
    verdict: str | None
    confidence: float | None
    techniques: tuple[str, ...]  # validated ATT&CK IDs
    n_hallucinated: int
    risk_signals: tuple[str, ...]
    eval_only: bool = False


@dataclass(frozen=True)
class Decision:
    action: str  # auto_close | queue | eval_only
    would_auto_close: bool
    audit_sample: bool
    reasons: tuple[str, ...]  # why it was not auto-closed (empty when it was)


def is_privileged(user: str | None, cfg: PolicyConfig) -> bool:
    """SYSTEM, admin and service accounts, and anything on the watch list."""
    if not user:
        return False
    name = user.split("@")[0].split("\\")[-1].strip().lower()
    full = user.strip().lower()
    if name in {u.lower() for u in cfg.privileged_users}:
        return True
    if full in {u.lower() for u in cfg.watch_list} or name in {u.lower() for u in cfg.watch_list}:
        return True
    return any(p.lower() in name for p in cfg.privileged_patterns)


def audit_draw(incident_id: str, seed: int) -> float:
    """A deterministic uniform draw in [0, 1) per incident, for the audit sample."""
    digest = hashlib.sha256(f"{seed}:{incident_id}".encode()).hexdigest()
    return int(digest[:16], 16) / 2**64


def blocking_reasons(inp: PolicyInput, cfg: PolicyConfig) -> list[str]:
    """Every auto-close condition that fails, in a fixed order."""
    reasons = []
    if inp.status != "ok" or inp.verdict is None:
        reasons.append(f"agent_{inp.status}")
    elif inp.verdict != "benign":
        reasons.append(f"verdict_{inp.verdict}")
    if inp.status == "ok" and (inp.confidence is None or inp.confidence < cfg.confidence_threshold):
        reasons.append("low_confidence")
    if inp.techniques:
        reasons.append("technique_mapped")
    if inp.n_hallucinated:
        reasons.append("citation_failure")
    reasons.extend(f"risk:{s}" for s in inp.risk_signals)
    return reasons


def decide(inp: PolicyInput, cfg: PolicyConfig) -> Decision:
    reasons = blocking_reasons(inp, cfg)
    would = not reasons
    audit = would and audit_draw(inp.incident_id, cfg.audit_seed) < cfg.audit_rate
    if inp.eval_only:
        return Decision(EVAL_ONLY, would, False, tuple(reasons))
    if not would:
        return Decision(QUEUE, False, False, tuple(reasons))
    if cfg.shadow_mode:
        return Decision(QUEUE, True, audit, ("shadow_mode", *(["audit_sample"] if audit else [])))
    if audit:
        return Decision(QUEUE, True, True, ("audit_sample",))
    return Decision(AUTO_CLOSE, True, False, ())
