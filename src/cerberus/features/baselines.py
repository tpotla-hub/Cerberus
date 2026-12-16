"""Per-user baselines: score each window as a deviation from the user's own fit windows.

Each feature is transformed (log1p for counts, raw for ratios) and compared with the
user's median and MAD-based spread from the fit windows: a robust z-score, floored spread
so constant features can't divide by zero. The window's baseline score is the mean of
its ``top_k`` largest positive z-scores (clipped), and the features with z at or above
``top_feature_z`` are named in ``top_features``, largest first.

Users with fewer than ``min_windows`` fit windows, or none, are scored against the
global baseline (all fit windows pooled) and flagged ``baseline_source = 'global'``.
With per-user baselines turned off (OTRF), every window uses the global baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cerberus.config import BaselineConfig
from cerberus.features.windows import FEATURES

MAD_TO_SD = 1.4826


def transform(df: pd.DataFrame, features: tuple[str, ...] = tuple(FEATURES)) -> pd.DataFrame:
    """Model-ready feature values: log1p(count) features, raw ratio features."""
    out = pd.DataFrame(index=df.index)
    for name in features:
        values = df[name].astype("float64")
        out[name] = np.log1p(values) if FEATURES[name] == "count" else values
    return out


def _min_scale(cfg: BaselineConfig, features: tuple[str, ...]) -> np.ndarray:
    return np.array(
        [cfg.min_scale_count if FEATURES[f] == "count" else cfg.min_scale_ratio for f in features]
    )


def _center_scale(x: pd.DataFrame, floor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    med = x.median().to_numpy()
    mad = (x - med).abs().median().to_numpy()
    return med, np.maximum(MAD_TO_SD * mad, floor)


@dataclass
class BaselineModel:
    features: tuple[str, ...]
    global_center: np.ndarray
    global_scale: np.ndarray
    user_center: pd.DataFrame  # index: user, columns: features
    user_scale: pd.DataFrame


def fit_baselines(
    fit: pd.DataFrame,
    cfg: BaselineConfig,
    per_user: bool,
    features: tuple[str, ...] = tuple(FEATURES),
) -> BaselineModel:
    """Fit the global baseline and, if enabled, one per user with enough fit windows."""
    if fit.empty:
        raise ValueError("no fit windows to build a baseline from")
    x = transform(fit, features)
    floor = _min_scale(cfg, features)
    g_center, g_scale = _center_scale(x, floor)

    cols = list(features)
    centers, scales = [], []
    if per_user:
        counts = fit["user"].value_counts()
        for user in sorted(counts[counts >= cfg.min_windows].index):
            c, s = _center_scale(x[fit["user"] == user], floor)
            centers.append(pd.Series(c, index=cols, name=user))
            scales.append(pd.Series(s, index=cols, name=user))
    empty = pd.DataFrame(columns=cols, dtype="float64")
    return BaselineModel(
        features=tuple(features),
        global_center=g_center,
        global_scale=g_scale,
        user_center=pd.DataFrame(centers) if centers else empty,
        user_scale=pd.DataFrame(scales) if scales else empty,
    )


def score_baselines(df: pd.DataFrame, model: BaselineModel, cfg: BaselineConfig) -> pd.DataFrame:
    """Return ``baseline_score``, ``baseline_source`` and ``top_features`` for each window."""
    x = transform(df, model.features).to_numpy()
    has_own = df["user"].isin(model.user_center.index).to_numpy()
    center = np.tile(model.global_center, (len(df), 1))
    scale = np.tile(model.global_scale, (len(df), 1))
    if has_own.any():
        users = df["user"].to_numpy()[has_own]
        center[has_own] = model.user_center.loc[users].to_numpy()
        scale[has_own] = model.user_scale.loc[users].to_numpy()

    z = np.clip((x - center) / scale, 0.0, cfg.z_clip)
    k = min(cfg.top_k, z.shape[1])
    top_k_mean = np.sort(z, axis=1)[:, -k:].mean(axis=1)

    names = np.array(list(model.features))
    order = np.argsort(-z, axis=1, kind="stable")
    top = [
        [str(names[j]) for j in row[:k] if zrow[j] >= cfg.top_feature_z]
        for row, zrow in zip(order, z, strict=True)
    ]
    return pd.DataFrame(
        {
            "baseline_score": top_k_mean,
            "baseline_source": np.where(has_own, "user", "global"),
            "top_features": top,
        },
        index=df.index,
    )
