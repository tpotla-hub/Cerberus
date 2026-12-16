"""A local MITRE ATT&CK Enterprise index, read from the STIX bundle with the standard library.

The bundle is downloaded once by ``scripts/download_attack.py`` into ``data/attack/`` (not
committed). Revoked techniques map to the technique that replaced them; deprecated ones
are left out, so the agent's technique IDs can be checked against current ATT&CK.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

ATTACK_VERSION = "20.1"
ATTACK_URL = (
    "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"
    f"enterprise-attack/enterprise-attack-{ATTACK_VERSION}.json"
)
ATTACK_FILE = f"enterprise-attack-{ATTACK_VERSION}.json"

TECHNIQUE_ID = re.compile(r"^T\d{4}(\.\d{3})?$")


@dataclass(frozen=True)
class Technique:
    id: str
    name: str
    tactics: tuple[str, ...]
    description: str

    @property
    def parent(self) -> str:
        return self.id.split(".")[0]

    @property
    def is_subtechnique(self) -> bool:
        return "." in self.id


def parent_of(technique_id: str) -> str:
    return technique_id.split(".")[0]


def _attack_id(obj: dict) -> str | None:
    for ref in obj.get("external_references") or []:
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return str(ref["external_id"])
    return None


def _first_paragraph(text: str, limit: int) -> str:
    text = re.sub(r"\(Citation:[^)]*\)", "", text or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # markdown links -> their text
    text = " ".join(text.split("\n\n")[0].split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class AttackIndex:
    """Current Enterprise techniques by ID, plus revoked IDs and the ID that replaced them."""

    def __init__(self, techniques: dict[str, Technique], revoked: dict[str, str]):
        self.techniques = techniques
        self.revoked = revoked

    @classmethod
    def from_stix(cls, bundle: dict) -> AttackIndex:
        objects = bundle.get("objects") or []
        by_stix: dict[str, dict] = {o["id"]: o for o in objects if "id" in o}
        techniques: dict[str, Technique] = {}
        revoked_stix: list[dict] = []
        for o in objects:
            if o.get("type") != "attack-pattern":
                continue
            tid = _attack_id(o)
            if not tid or not TECHNIQUE_ID.match(tid):
                continue
            if o.get("revoked"):
                revoked_stix.append(o)
                continue
            if o.get("x_mitre_deprecated"):
                continue
            tactics = tuple(
                p["phase_name"]
                for p in o.get("kill_chain_phases") or []
                if p.get("kill_chain_name") == "mitre-attack"
            )
            techniques[tid] = Technique(
                tid, o.get("name", ""), tactics, _first_paragraph(o.get("description", ""), 400)
            )

        revoked_by = {
            o["source_ref"]: o["target_ref"]
            for o in objects
            if o.get("type") == "relationship" and o.get("relationship_type") == "revoked-by"
        }
        revoked: dict[str, str] = {}
        for o in revoked_stix:
            target, seen = revoked_by.get(o["id"]), set()
            while target in revoked_by and target not in seen:  # follow revocation chains
                seen.add(target)
                target = revoked_by[target]
            new_id = _attack_id(by_stix.get(target, {})) if target else None
            if new_id in techniques:
                revoked[_attack_id(o)] = new_id
        return cls(techniques, revoked)

    @classmethod
    def load(cls, path: Path) -> AttackIndex:
        with open(path, encoding="utf-8") as f:
            return cls.from_stix(json.load(f))

    def canonical(self, technique_id: str) -> str | None:
        """The current ID for ``technique_id`` (following revocations), or None if unknown."""
        tid = technique_id.strip().upper()
        if tid in self.techniques:
            return tid
        return self.revoked.get(tid)

    def lookup(self, query: str, limit: int = 5) -> list[Technique]:
        """Techniques by exact ID, else by keyword in the name (then the description)."""
        q = query.strip()
        tid = self.canonical(q) if TECHNIQUE_ID.match(q.upper()) else None
        if tid:
            return [self.techniques[tid]]
        words = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if len(w) > 1]
        if not words:
            return []

        def score(t: Technique) -> tuple[int, int, str]:
            name, desc = t.name.lower(), t.description.lower()
            return (
                sum(w in name for w in words),
                sum(w in desc for w in words),
                t.id,
            )

        scored = [(score(t), t) for t in self.techniques.values()]
        hits = [(s, t) for s, t in scored if s[0] or s[1] == len(words)]
        hits.sort(key=lambda st: (-st[0][0], -st[0][1], st[0][2]))
        return [t for _, t in hits[:limit]]
