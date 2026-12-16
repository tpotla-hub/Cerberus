"""The auto-close policy: one test per condition (CLAUDE.md rule), plus the safety nets."""

from dataclasses import replace

import pytest

from cerberus.config import load_settings
from cerberus.policy.autoclose import (
    AUTO_CLOSE,
    EVAL_ONLY,
    QUEUE,
    PolicyInput,
    audit_draw,
    decide,
    is_privileged,
)

LIVE = load_settings().policy.model_copy(update={"shadow_mode": False, "audit_rate": 0.0})
CLEAN = PolicyInput(
    incident_id="inc-1",
    status="ok",
    verdict="benign",
    confidence=0.95,
    techniques=(),
    n_hallucinated=0,
    risk_signals=(),
)


def test_clean_benign_verdict_is_auto_closed():
    d = decide(CLEAN, LIVE)
    assert d.action == AUTO_CLOSE and d.would_auto_close and d.reasons == ()


# --- condition 1: the agent produced a valid verdict
@pytest.mark.parametrize("status", ["invalid", "refused", "error", "budget_stop"])
def test_condition_valid_verdict(status):
    d = decide(replace(CLEAN, status=status, verdict=None, confidence=None), LIVE)
    assert d.action == QUEUE and f"agent_{status}" in d.reasons


# --- condition 2: the verdict is benign
@pytest.mark.parametrize("verdict", ["suspicious", "malicious"])
def test_condition_benign(verdict):
    d = decide(replace(CLEAN, verdict=verdict, confidence=0.99), LIVE)
    assert d.action == QUEUE and d.reasons == (f"verdict_{verdict}",)


# --- condition 3: confidence at or above the threshold
def test_condition_confidence():
    assert decide(replace(CLEAN, confidence=0.89), LIVE).reasons == ("low_confidence",)
    assert decide(replace(CLEAN, confidence=0.9), LIVE).action == AUTO_CLOSE  # at threshold


# --- condition 4: no ATT&CK technique mapped
def test_condition_no_technique():
    d = decide(replace(CLEAN, techniques=("T1003.001",)), LIVE)
    assert d.action == QUEUE and d.reasons == ("technique_mapped",)


# --- condition 5: no citation failures
def test_condition_no_hallucinated_citations():
    d = decide(replace(CLEAN, n_hallucinated=1), LIVE)
    assert d.action == QUEUE and d.reasons == ("citation_failure",)


# --- condition 6: no high-risk signal
@pytest.mark.parametrize(
    "signal",
    ["new_host_with_failures", "injection_flag", "anomaly_above_ceiling", "privileged_account"],
)
def test_condition_no_risk_signal(signal):
    d = decide(replace(CLEAN, risk_signals=(signal,)), LIVE)
    assert d.action == QUEUE and d.reasons == (f"risk:{signal}",)


def test_all_failing_conditions_are_reported():
    d = decide(
        replace(
            CLEAN,
            verdict="malicious",
            techniques=("T1",),
            n_hallucinated=2,
            risk_signals=("injection_flag",),
        ),
        LIVE,
    )
    assert d.reasons == (
        "verdict_malicious",
        "technique_mapped",
        "citation_failure",
        "risk:injection_flag",
    )


# --- safety nets
def test_shadow_mode_labels_but_still_queues():
    shadow = LIVE.model_copy(update={"shadow_mode": True})
    d = decide(CLEAN, shadow)
    assert d.action == QUEUE and d.would_auto_close and d.reasons == ("shadow_mode",)
    assert load_settings().policy.shadow_mode is True  # on by default


def test_audit_sample_is_seeded_and_about_five_percent():
    cfg = LIVE.model_copy(update={"audit_rate": 0.05})
    ids = [f"inc-{i}" for i in range(4000)]
    picked = [i for i in ids if decide(replace(CLEAN, incident_id=i), cfg).audit_sample]
    assert 0.035 < len(picked) / len(ids) < 0.065
    assert picked == [i for i in ids if decide(replace(CLEAN, incident_id=i), cfg).audit_sample]
    d = decide(replace(CLEAN, incident_id=picked[0]), cfg)
    assert d.action == QUEUE and d.would_auto_close and d.reasons == ("audit_sample",)
    assert audit_draw("x", 1) != audit_draw("x", 2)


def test_audit_only_applies_to_would_auto_close():
    cfg = LIVE.model_copy(update={"audit_rate": 1.0})
    assert not decide(replace(CLEAN, verdict="malicious"), cfg).audit_sample


def test_eval_only_cases_are_never_queued_or_closed():
    d = decide(replace(CLEAN, eval_only=True), LIVE)
    assert d.action == EVAL_ONLY and d.would_auto_close
    d = decide(replace(CLEAN, eval_only=True, verdict="malicious"), LIVE)
    assert d.action == EVAL_ONLY and not d.would_auto_close


@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ("SYSTEM@NT AUTHORITY", True),
        ("NT AUTHORITY\\SYSTEM", True),
        ("Administrator@SHIRE", True),
        ("svc_backup@SHIRE", True),
        ("sqlservice", True),
        ("pgustavo@THESHIRE", False),
        ("U123@DOM1", False),
        (None, False),
    ],
)
def test_privileged_accounts(user, expected):
    assert is_privileged(user, LIVE) is expected


def test_watch_list():
    cfg = LIVE.model_copy(update={"watch_list": ["U123@DOM1"]})
    assert is_privileged("u123@dom1", cfg)
