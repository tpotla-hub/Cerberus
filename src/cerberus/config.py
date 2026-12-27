"""Project configuration, loaded from config/default.toml into Pydantic models."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.toml"


class Paths(BaseModel):
    raw_lanl: Path
    raw_otrf: Path
    processed_lanl: Path
    processed_otrf: Path
    database: Path
    attack: Path
    llm_cache: Path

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
    # LANL: last validation day (inclusive); later days are test. None = split the
    # post-baseline days 50/50 by time.
    validation_end_day: int | None = Field(default=None, ge=0)
    max_gap_windows: int = Field(ge=0)


class SourceConfig(BaseModel):
    per_user_baselines: bool


class Price(BaseModel):
    input: float = Field(ge=0)  # USD per 1M input tokens
    output: float = Field(ge=0)  # USD per 1M output tokens


class LLMConfig(BaseModel):
    backend: Literal["ollama", "anthropic"]
    model: str
    ollama_url: str
    ollama_context_tokens: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    effort: str
    run_budget_usd: float = Field(ge=0)
    timeout_s: float = Field(gt=0)
    prices: dict[str, Price]

    def with_env(self, env: Mapping[str, str]) -> LLMConfig:
        """Apply the CERBERUS_LLM_BACKEND / CERBERUS_LLM_MODEL overrides."""
        update = {}
        if env.get("CERBERUS_LLM_BACKEND"):
            update["backend"] = env["CERBERUS_LLM_BACKEND"]
        if env.get("CERBERUS_LLM_MODEL"):
            update["model"] = env["CERBERUS_LLM_MODEL"]
        return LLMConfig.model_validate({**self.model_dump(), **update})


class AgentConfig(BaseModel):
    max_tool_calls: int = Field(ge=0)
    card_events: int = Field(ge=0)


class PolicyConfig(BaseModel):
    confidence_threshold: float = Field(ge=0.0, le=1.0)
    risk_ceiling: float = Field(ge=0.0, le=1.0)
    shadow_mode: bool = True
    audit_rate: float = Field(ge=0.0, le=1.0)
    audit_seed: int
    privileged_users: list[str] = []
    privileged_patterns: list[str] = []
    watch_list: list[str] = []


class EvalConfig(BaseModel):
    seed: int


class FeedbackConfig(BaseModel):
    seed: int
    model: str
    budget_usd: float = Field(gt=0)
    n_val_redteam: int = Field(ge=0)
    n_val_other: int = Field(ge=0)
    n_test_redteam: int = Field(ge=0)
    n_test_other: int = Field(ge=0)
    known_admin_min_days: int = Field(ge=1)
    n_examples: int = Field(ge=0)
    time_base_s: float = Field(ge=0)
    time_per_event_s: float = Field(ge=0)
    time_max_events: int = Field(ge=0)
    time_summary_factor: float = Field(gt=0, le=1)
    agreement_rate: float = Field(gt=0, le=1)
    agreement_window: int = Field(ge=1)
    confidence_grid_min: float = Field(ge=0, lt=1)


class EvaluationConfig(BaseModel):
    seed: int
    budget_usd: float = Field(gt=0)
    bootstrap: int = Field(ge=100)
    n_final_redteam: int = Field(ge=0)
    n_final_other: int = Field(ge=0)
    n_injection: int = Field(ge=0)


class Settings(BaseModel):
    paths: Paths
    lanl: LanlConfig
    features: FeatureConfig
    baseline: BaselineConfig
    iforest: IForestConfig
    scoring: ScoringConfig
    sources: dict[str, SourceConfig]
    llm: LLMConfig
    agent: AgentConfig
    policy: PolicyConfig
    eval: EvalConfig
    feedback: FeedbackConfig
    evaluation: EvaluationConfig


def load_settings(path: Path = DEFAULT_CONFIG, root: Path = REPO_ROOT) -> Settings:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    settings = Settings.model_validate(raw)
    settings.paths = settings.paths.resolved(root)
    return settings
