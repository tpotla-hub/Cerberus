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
    database: Path

    def resolved(self, root: Path) -> Paths:
        """Return a copy with relative paths anchored at ``root``."""
        return Paths(**{k: (v if v.is_absolute() else root / v) for k, v in self})


class LanlConfig(BaseModel):
    seed: int
    user_sample_rate: float = Field(ge=0.0, le=1.0)
    baseline_days: int = Field(ge=0)
    block_size_mb: int = Field(gt=0)


class FeatureConfig(BaseModel):
    window_seconds: int = Field(gt=0)
    off_hours_start: int = Field(ge=0, le=24)
    off_hours_end: int = Field(ge=0, le=24)
    rare_process_max_users: int = Field(ge=0)
    rare_event_type_share: float = Field(ge=0.0, le=1.0)
    drop_machine_accounts: bool = True


class BaselineConfig(BaseModel):
    min_windows: int = Field(ge=1)
    top_k: int = Field(ge=1)
    z_clip: float = Field(gt=0)
    min_scale_count: float = Field(gt=0)
    min_scale_ratio: float = Field(gt=0)
    top_feature_z: float = Field(ge=0)


class IForestConfig(BaseModel):
    seed: int
    n_estimators: int = Field(gt=0)


class ScoringConfig(BaseModel):
    target_recall: float = Field(gt=0.0, le=1.0)
    weight_grid: list[float]
    default_weight: float = Field(ge=0.0, le=1.0)
    feature_set: str = "all"
    otrf_alert_quantile: float = Field(ge=0.0, lt=1.0)
    min_split_share: float = Field(ge=0.0, le=0.5)
    max_gap_windows: int = Field(ge=0)


class SourceConfig(BaseModel):
    per_user_baselines: bool


class Settings(BaseModel):
    paths: Paths
    lanl: LanlConfig
    features: FeatureConfig
    baseline: BaselineConfig
    iforest: IForestConfig
    scoring: ScoringConfig
    sources: dict[str, SourceConfig]


def load_settings(path: Path = DEFAULT_CONFIG, root: Path = REPO_ROOT) -> Settings:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    settings = Settings.model_validate(raw)
    settings.paths = settings.paths.resolved(root)
    return settings
