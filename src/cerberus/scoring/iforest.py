"""Isolation Forest over the window features (same transform as the baselines)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from cerberus.config import IForestConfig
from cerberus.features.baselines import transform
from cerberus.features.windows import FEATURES


@dataclass(frozen=True)
class IForestModel:
    forest: IsolationForest
    features: tuple[str, ...]


def fit_iforest(
    fit: pd.DataFrame, cfg: IForestConfig, features: tuple[str, ...] = tuple(FEATURES)
) -> IForestModel:
    """Fit on the fit windows only, contamination left at 'auto', fixed seed."""
    if len(fit) < 2:
        raise ValueError("Isolation Forest needs at least 2 fit windows")
    forest = IsolationForest(
        n_estimators=cfg.n_estimators, contamination="auto", random_state=cfg.seed
    )
    forest.fit(transform(fit, features).to_numpy())
    return IForestModel(forest, tuple(features))


def score_iforest(model: IForestModel, df: pd.DataFrame) -> np.ndarray:
    """Anomaly score per window: higher is more anomalous (same features as the fit)."""
    return -model.forest.score_samples(transform(df, model.features).to_numpy())
