"""Isolation Forest over the window features (same transform as the baselines)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from cerberus.config import IForestConfig
from cerberus.features.baselines import transform


def fit_iforest(fit: pd.DataFrame, cfg: IForestConfig) -> IsolationForest:
    """Fit on the fit windows only, contamination left at 'auto', fixed seed."""
    if len(fit) < 2:
        raise ValueError("Isolation Forest needs at least 2 fit windows")
    model = IsolationForest(
        n_estimators=cfg.n_estimators, contamination="auto", random_state=cfg.seed
    )
    model.fit(transform(fit).to_numpy())
    return model


def score_iforest(model: IsolationForest, df: pd.DataFrame) -> np.ndarray:
    """Anomaly score per window: higher is more anomalous."""
    return -model.score_samples(transform(df).to_numpy())
