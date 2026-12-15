"""Download the chosen OTRF atomic Windows datasets into data/raw/otrf/<dataset_id>/.

For each dataset: the metadata YAML, then every 'Host' file it links to. Files already on
disk are skipped. Only links inside the OTRF Security-Datasets repository are followed.
Archives are not extracted here; the loader reads JSON straight out of them.
"""

from __future__ import annotations

import ssl
import sys
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import certifi

from cerberus.config import load_settings
from cerberus.ingest.otrf import parse_metadata
from cerberus.ingest.otrf_datasets import DATASETS, METADATA_URL, REPO_RAW

TIMEOUT_S = 120
# python.org builds of Python on macOS ship without CA roots; use certifi's bundle.
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def fetch(url: str, dest: Path) -> None:
    if not url.startswith(REPO_RAW):
        raise ValueError(f"refusing to fetch outside the OTRF repo: {url}")
    if dest.exists():
        print(f"  have {dest.name}")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with (
        urllib.request.urlopen(url, timeout=TIMEOUT_S, context=SSL_CONTEXT) as resp,
        open(tmp, "wb") as f,
    ):
        while chunk := resp.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)
    print(f"  got  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")


def main() -> int:
    root = load_settings().paths.raw_otrf
    for dataset_id in DATASETS:
        print(dataset_id)
        folder = root / dataset_id
        folder.mkdir(parents=True, exist_ok=True)
        meta_path = folder / "metadata.yaml"
        fetch(METADATA_URL.format(dataset_id=dataset_id), meta_path)
        meta = parse_metadata(meta_path)
        if meta.dataset_id != dataset_id:
            raise ValueError(f"{meta_path} describes {meta.dataset_id}, expected {dataset_id}")
        if not meta.host_files:
            print("  WARNING: no host files listed")
        for url in meta.host_files:
            fetch(url, folder / Path(urlparse(url).path).name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
