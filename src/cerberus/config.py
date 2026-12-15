"""Project configuration, loaded from config/default.toml into Pydantic models."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.toml"


class Paths(BaseModel):
    raw_lanl: Path
    raw_otrf: Path
    processed_lanl: Path
    processed_otrf: Path

    def resolved(self, root: Path) -> Paths:
        """Return a copy with relative paths anchored at ``root``."""
        return Paths(**{k: (v if v.is_absolute() else root / v) for k, v in self})


class LanlConfig(BaseModel):
    seed: int
    user_sample_rate: float = Field(ge=0.0, le=1.0)
    baseline_days: int = Field(ge=0)
    block_size_mb: int = Field(gt=0)


class Settings(BaseModel):
    paths: Paths
    lanl: LanlConfig


def load_settings(path: Path = DEFAULT_CONFIG, root: Path = REPO_ROOT) -> Settings:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    settings = Settings.model_validate(raw)
    settings.paths = settings.paths.resolved(root)
    return settings
