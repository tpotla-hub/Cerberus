import numpy as np
import pandas as pd
import pytest

from cerberus.config import BaselineConfig
from cerberus.features.baselines import fit_baselines, score_baselines, transform
from cerberus.features.windows import FEATURES

CFG = BaselineConfig(
    min_windows=3,
    top_k=3,
    z_clip=10.0,
    min_scale_count=0.25,
    min_scale_ratio=0.05,
    top_feature_z=2.0,
)


def _win(user, **feats):
    row = {"user": user, **{f: 0 for f in FEATURES}}
    row.update(feats)
    return row


def _df(rows):
    return pd.DataFrame(rows)


def _history(user, n, **feats):
    """n quiet fit windows with slightly varying event counts."""
    return [_win(user, n_events=10 + i % 3, n_success=10, **feats) for i in range(n)]


def test_transform_log_scales_counts_only():
    t = transform(_df([_win("a", n_events=9, failure_ratio=0.5)]))
    assert t.loc[0, "n_events"] == pytest.approx(np.log(10))
    assert t.loc[0, "failure_ratio"] == 0.5


def test_user_with_history_is_scored_against_own_baseline():
    fit = _df(_history("alice", 5) + _history("bob", 5, n_dst_hosts=20))
    model = fit_baselines(fit, CFG, per_user=True)
    # 20 destination hosts is normal for bob, a big jump for alice
    test = _df([_win("alice", n_events=11, n_success=10, n_dst_hosts=20),
                _win("bob", n_events=11, n_success=10, n_dst_hosts=20)])  # fmt: skip
    s = score_baselines(test, model, CFG)
    assert list(s["baseline_source"]) == ["user", "user"]
    assert s.loc[0, "baseline_score"] > s.loc[1, "baseline_score"]
    assert s.loc[0, "top_features"][0] == "n_dst_hosts"
    assert s.loc[1, "top_features"] == []


def test_user_with_no_history_falls_back_to_global_and_is_flagged():
    fit = _df(_history("alice", 5))
    model = fit_baselines(fit, CFG, per_user=True)
    s = score_baselines(_df([_win("newcomer", n_events=11, n_success=10)]), model, CFG)
    assert s.loc[0, "baseline_source"] == "global"
    assert np.isfinite(s.loc[0, "baseline_score"])


def test_user_with_too_little_history_falls_back_to_global():
    fit = _df(_history("alice", 5) + _history("sparse", 2))  # min_windows = 3
    model = fit_baselines(fit, CFG, per_user=True)
    assert "sparse" not in model.user_center.index
    s = score_baselines(_df([_win("sparse"), _win("alice")]), model, CFG)
    assert list(s["baseline_source"]) == ["global", "user"]


def test_per_user_off_uses_global_for_everyone():
    fit = _df(_history("alice", 5))
    model = fit_baselines(fit, CFG, per_user=False)
    assert model.user_center.empty
    s = score_baselines(_df([_win("alice")]), model, CFG)
    assert s.loc[0, "baseline_source"] == "global"


def test_constant_features_do_not_divide_by_zero_and_scores_are_clipped():
    fit = _df(_history("alice", 5))  # n_failure is always 0: MAD = 0
    model = fit_baselines(fit, CFG, per_user=True)
    s = score_baselines(_df([_win("alice", n_failure=10**9)]), model, CFG)
    assert np.isfinite(s.loc[0, "baseline_score"])
    assert s.loc[0, "baseline_score"] <= CFG.z_clip


def test_typical_window_scores_lower_than_unusual_one():
    fit = _df(_history("alice", 6))
    model = fit_baselines(fit, CFG, per_user=True)
    s = score_baselines(
        _df([_win("alice", n_events=11, n_success=10),
             _win("alice", n_events=400, n_success=10, n_failure=50, n_new_dst_hosts=9)]),
        model, CFG,
    )  # fmt: skip
    assert s.loc[0, "baseline_score"] == 0.0
    assert s.loc[1, "baseline_score"] > 2.0
    assert set(s.loc[1, "top_features"]) == {"n_events", "n_failure", "n_new_dst_hosts"}


def test_empty_fit_set_is_an_error():
    with pytest.raises(ValueError):
        fit_baselines(_df([_win("a")]).iloc[0:0], CFG, per_user=True)


def test_baselines_use_only_the_given_feature_set():
    from cerberus.features.windows import FEATURE_SETS

    fit = _df(_history("alice", 5))
    features = FEATURE_SETS["no_shares"]
    model = fit_baselines(fit, CFG, per_user=True, features=features)
    assert model.features == features
    assert list(model.user_center.columns) == list(features)
    # a jump in a share feature is invisible to the no_shares set
    s = score_baselines(_df([_win("alice", n_events=11, n_success=10, new_dst_share=1.0)]),
                        model, CFG)  # fmt: skip
    assert s.loc[0, "baseline_score"] == 0.0
