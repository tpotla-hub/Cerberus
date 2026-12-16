"""Download MITRE ATT&CK Enterprise (STIX 2.1, pinned version) into data/attack/.

  uv run python scripts/download_attack.py

Skips the download when the file is already there. data/ is never committed.
"""

from __future__ import annotations

import hashlib
import ssl
import sys
import urllib.request

import certifi

from cerberus.agent.attack import ATTACK_FILE, ATTACK_URL, AttackIndex
from cerberus.config import load_settings

# python.org builds of Python on macOS ship without CA roots; use certifi's bundle.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def main() -> int:
    dest = load_settings().paths.attack / ATTACK_FILE
    if dest.exists():
        print(f"Already present: {dest}")
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.part")
        print(f"Downloading {ATTACK_URL}")
        with (
            urllib.request.urlopen(ATTACK_URL, timeout=300, context=SSL_CONTEXT) as resp,
            open(tmp, "wb") as out,
        ):
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        tmp.rename(dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    index = AttackIndex.load(dest)
    print(
        f"{dest.name}: sha256 {digest[:16]}…, {len(index.techniques):,} current techniques, "
        f"{len(index.revoked):,} revoked IDs mapped"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
