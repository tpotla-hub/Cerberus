"""A keyword-match baseline for ATT&CK mapping (design: "compared against a keyword-match
baseline").

For each case it takes the executable names in the events' process and command-line
fields (``schtasks``, ``wmic``, ``mshta``, ...), drops names that appear in more than
half of all cases (``svchost``, ``conhost`` and other background noise), and ranks
techniques by how many of the remaining names occur as words in the technique's MITRE
name (weight 2) or description (weight 1). The top ``k`` are its prediction.

It reads only the event text and the public MITRE data: no labels, no dataset IDs, and no
hand-written keyword -> technique table (that would encode knowledge of the 20 datasets).
"""

from __future__ import annotations

import re
from collections import Counter

from cerberus.agent.attack import AttackIndex

_EXT = (".exe", ".dll", ".ps1", ".py", ".bat", ".cmd", ".vbs", ".js", ".hta")
_SPLIT = re.compile(r"[\s\"',;|]+")
_PATH = re.compile(r"[\\/]")


def executables(texts: list[str | None]) -> set[str]:
    """Lower-cased base names of executables and scripts named in process paths and
    command lines (any token ending in an executable or script extension)."""
    out: set[str] = set()
    for t in texts:
        if not t:
            continue
        for token in _SPLIT.split(str(t)):
            base = _PATH.split(token)[-1].lower()
            for ext in _EXT:
                if base.endswith(ext):
                    name = base[: -len(ext)]
                    if len(name) > 2 and re.fullmatch(r"[a-z0-9_-]+", name):
                        out.add(name)
                    break
    return out


def common_names(per_case: dict[str, set[str]], max_share: float = 0.5) -> set[str]:
    counts = Counter(n for names in per_case.values() for n in names)
    return {n for n, c in counts.items() if c > max_share * len(per_case)}


def predict(attack: AttackIndex, names: set[str], k: int = 3) -> list[str]:
    if not names:
        return []
    scored = []
    for t in attack.techniques.values():
        name, desc = t.name.lower(), t.description.lower()
        s = sum(2 * bool(re.search(rf"\b{re.escape(n)}\b", name)) for n in names) + sum(
            bool(re.search(rf"\b{re.escape(n)}\b", desc)) for n in names
        )
        if s:
            scored.append((-s, t.id))
    return [tid for _, tid in sorted(scored)[:k]]
