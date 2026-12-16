import numpy as np
import pandas as pd
import pytest

from cerberus.config import IForestConfig
from cerberus.features.windows import FEATURES
from cerberus.scoring.combine import (
    choose_weight,
    combine,
    evaluate_at,
    percentile_against,
    threshold_for_quantile,
    threshold_for_recall,
)
from cerberus.scoring.iforest import fit_iforest, score_iforest

IF_CFG = IForestConfig(seed=11, n_estimators=50)


def _windows(n, rng, outliers=0):
    data = {f: rng.poisson(5, n).astype(float) for f in FEATURES}
    data["failure_ratio"] = rng.uniform(0, 0.1, n)
    data["off_hours_ratio"] = rng.uniform(0, 0.2, n)
    df = pd.DataFrame(data)
    if outliers:
        # unusual on every count feature: IF picks features at random, so a window odd on
        # only a few of 17 features barely stands out (see the decision log)
        counts = [f for f, kind in FEATURES.items() if kind == "count"]
        df.loc[: outliers - 1, counts] = 500.0
    return df


def test_iforest_is_repeatable_with_the_seed_and_ranks_outliers_high():
    rng = np.random.default_rng(0)
    fit, test = _windows(200, rng), _windows(20, rng, outliers=2)
    a = score_iforest(fit_iforest(fit, IF_CFG), test)
    b = score_iforest(fit_iforest(fit, IF_CFG), test)
    c = score_iforest(fit_iforest(fit, IF_CFG.model_copy(update={"seed": 12})), test)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert set(np.argsort(-a)[:2]) == {0, 1}


def test_iforest_needs_two_fit_windows():
    with pytest.raises(ValueError):
        fit_iforest(_windows(1, np.random.default_rng(0)), IF_CFG)


def test_percentile_against_reference():
    ref = np.array([1.0, 2.0, 3.0, 4.0])
    np.testing.assert_allclose(percentile_against(ref, [0.5, 2.0, 2.5, 9.0]), [0, 0.5, 0.5, 1])


def test_combine_endpoints_are_the_single_components():
    b, i = np.array([0.1, 0.9]), np.array([0.8, 0.2])
    np.testing.assert_allclose(combine(b, i, 1.0), b)
    np.testing.assert_allclose(combine(b, i, 0.0), i)
    np.testing.assert_allclose(combine(b, i, 0.5), [0.45, 0.55])
    with pytest.raises(ValueError):
        combine(b, i, 1.5)


def test_threshold_for_recall_is_the_highest_that_meets_the_target():
    scores = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.1])
    labeled = np.array([0, 10, 0, 9, 0, 1])  # 20 labeled events
    assert threshold_for_recall(scores, labeled, 0.95) == 0.6  # 19/20 = 95%
    assert threshold_for_recall(scores, labeled, 1.0) == 0.1
    assert threshold_for_recall(scores, labeled, 0.5) == 0.8
    at = evaluate_at(scores, labeled, 0.6)
    assert (at.alerts, at.recall, at.precision) == (4, 0.95, 0.5)
    assert at.volume_reduction == pytest.approx(1 - 4 / 6)
    with pytest.raises(ValueError):
        threshold_for_recall(scores, np.zeros(6), 0.95)


def test_threshold_for_quantile_alerts_on_top_share():
    scores = np.arange(100, dtype=float)
    thr = threshold_for_quantile(scores, 0.90)
    assert (scores >= thr).sum() == 10


def test_choose_weight_prefers_the_component_that_separates_labels():
    # baseline separates the labeled windows cleanly; Isolation Forest does not
    labeled = np.array([5, 5, 0, 0, 0, 0])
    b = np.array([0.95, 0.9, 0.2, 0.1, 0.3, 0.25])
    i = np.array([0.1, 0.2, 0.9, 0.95, 0.85, 0.8])
    w, at = choose_weight(b, i, labeled, [0.0, 0.5, 1.0], 0.95)
    assert w == 1.0
    assert at.precision == 1.0


def test_iforest_uses_only_the_given_features():
    from cerberus.features.windows import FEATURE_SETS

    rng = np.random.default_rng(1)
    fit, test = _windows(100, rng), _windows(5, rng)
    model = fit_iforest(fit, IF_CFG, FEATURE_SETS["no_shares"])
    assert model.features == FEATURE_SETS["no_shares"]
    before = score_iforest(model, test)
    test["new_dst_share"] = 1.0  # not in the feature set: scores don't move
    np.testing.assert_array_equal(before, score_iforest(model, test))
