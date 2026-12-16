from pathlib import Path

import pytest

from cerberus.agent.attack import AttackIndex, parent_of

MINI = Path(__file__).parent / "fixtures" / "attack" / "enterprise-attack-mini.json"


@pytest.fixture(scope="module")
def index() -> AttackIndex:
    return AttackIndex.load(MINI)


def test_current_techniques_only(index):
    assert set(index.techniques) == {"T1003", "T1003.001", "T1059", "T1059.001", "T1021"}
    t = index.techniques["T1003.001"]
    assert t.name == "LSASS Memory"
    assert t.tactics == ("credential-access",)
    assert t.parent == "T1003" and t.is_subtechnique


def test_description_is_cleaned(index):
    assert index.techniques["T1003"].description == "Adversaries may attempt to dump credentials ."
    assert "(https://" not in index.techniques["T1003.001"].description


def test_canonical_follows_revocation_and_drops_unknown(index):
    assert index.canonical("t1059.001") == "T1059.001"
    assert index.canonical("T1086") == "T1059.001"  # revoked -> replacement
    assert index.canonical("T1999") is None  # deprecated
    assert index.canonical("T4242") is None  # never existed


def test_lookup_by_id_and_keyword(index):
    assert [t.id for t in index.lookup("T1003.001")] == ["T1003.001"]
    assert [t.id for t in index.lookup("T1086")] == ["T1059.001"]
    assert [t.id for t in index.lookup("powershell")] == ["T1059.001"]
    assert index.lookup("lsass")[0].id == "T1003.001"  # description match
    assert index.lookup("zzz nothing") == []
    assert index.lookup("") == []


def test_parent_of():
    assert parent_of("T1003.001") == "T1003"
    assert parent_of("T1021") == "T1021"
