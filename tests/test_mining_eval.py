import numpy as np
import pytest

from src.evaluation.mining_eval import budget_curve, lift_at_budget, rankdata, spearman


def test_rankdata_ties():
    np.testing.assert_allclose(rankdata([10, 20, 20, 30]), [1, 2.5, 2.5, 4])


def test_spearman_monotonic_and_nan_safe():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 2, 3, np.nan, 5], [1, 2, 3, 99, 5]) == pytest.approx(1.0)


def test_lift_of_perfect_score():
    errors = np.array([0, 0, 0, 0, 10.0])
    assert lift_at_budget([4], errors) == pytest.approx(5.0)


def test_budget_curve_score_equal_to_errors_matches_oracle():
    rng = np.random.default_rng(0)
    errors = rng.poisson(2, size=200).astype(float)
    rows = budget_curve(errors, errors, fractions=(0.1, 0.5), trials=50)
    for r in rows:
        assert r["method"] == pytest.approx(r["oracle"])
        assert r["method"] >= r["random"]
        assert 0 <= r["random_p05"] <= r["random"] <= r["random_p95"] <= 1


def test_budget_curve_random_score_is_near_random():
    rng = np.random.default_rng(1)
    errors = rng.poisson(2, size=2000).astype(float)
    rows = budget_curve(rng.random(2000), errors, fractions=(0.2,), trials=50)
    assert rows[0]["lift_vs_random"] == pytest.approx(1.0, abs=0.15)


def test_budget_curve_requires_errors():
    with pytest.raises(ValueError):
        budget_curve(np.ones(5), np.zeros(5))
