import gzip
import shutil
import zipfile
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def lanl_raw(tmp_path: Path) -> tuple[Path, Path]:
    """The synthetic LANL fixtures, gzipped like the real downloads."""
    out = []
    for name in ("auth.txt", "redteam.txt"):
        dst = tmp_path / "raw" / f"{name}.gz"
        dst.parent.mkdir(parents=True, exist_ok=True)
        with open(FIXTURES / "lanl" / name, "rb") as src, gzip.open(dst, "wb") as gz:
            shutil.copyfileobj(src, gz)
        out.append(dst)
    return out[0], out[1]


@pytest.fixture
def otrf_raw(tmp_path: Path) -> Path:
    """A raw OTRF folder holding the synthetic dataset, with its events zipped."""
    src = FIXTURES / "otrf" / "SDWIN-000000000001"
    dst = tmp_path / "raw_otrf" / src.name
    dst.mkdir(parents=True)
    shutil.copy(src / "metadata.yaml", dst / "metadata.yaml")
    with zipfile.ZipFile(dst / "synthetic.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(src / "events.json", arcname="synthetic_2020-09-21.json")
        zf.writestr("readme.txt", "not json, must be skipped")
    return dst.parent
