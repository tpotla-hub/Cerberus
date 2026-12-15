import gzip
import shutil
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
