import numpy as np
import pytest

from ac import objective, optimal_holdings, twap_holdings
from evaluate import StaticSchedule, evaluate, rollout
from market import MarketParams, TrueMarket
from train import train


@pytest.fixture(scope="module")
def params():
    return MarketParams()


@pytest.fixture(scope="module")
def c_real(params):
    ctrl, _ = train(lambda s: TrueMarket(params, seed=s), params, seed=0)
    return ctrl


def test_c_real_within_2pct_of_ac_optimum(params, c_real):
    ac_obj = objective(params, optimal_holdings(params))
    c_obj = objective(params, rollout(c_real, TrueMarket(params))[0])
    assert c_obj <= 1.02 * ac_obj
    assert c_obj < objective(params, twap_holdings(params))


def test_c_real_evaluate_within_2pct_of_ac(params, c_real):
    n_paths = 20_000
    ac = evaluate(StaticSchedule(params, optimal_holdings(params)), lambda: TrueMarket(params, seed=11), n_paths)
    c = evaluate(c_real, lambda: TrueMarket(params, seed=11), n_paths)
    assert c["objective"] <= 1.02 * ac["objective"]


def test_train_deterministic_given_seed(params):
    f = lambda s: TrueMarket(params, seed=s)
    a, ha = train(f, params, generations=3, popsize=8, n_rollouts=2, seed=1)
    b, hb = train(f, params, generations=3, popsize=8, n_rollouts=2, seed=1)
    np.testing.assert_array_equal(a.theta, b.theta)
    assert ha == hb


def test_train_leaves_global_numpy_rng_untouched(params):
    np.random.seed(123)
    expected = np.random.random(5)
    np.random.seed(123)
    train(lambda s: TrueMarket(params, seed=s), params, generations=2, popsize=8, n_rollouts=2, seed=0)
    np.testing.assert_array_equal(np.random.random(5), expected)
