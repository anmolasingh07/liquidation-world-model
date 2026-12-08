import numpy as np
import pytest

from ac import objective, optimal_holdings, trades, twap_holdings
from controller import Controller
from market import MarketParams, TrueMarket
from train import evaluate, holdings, train


class StaticPolicy:
    def __init__(self, x):
        self.n = trades(x)

    def act(self, obs):
        k = round((1.0 - obs[0]) * len(self.n))
        return self.n[k]


@pytest.fixture(scope="module")
def params():
    return MarketParams()


@pytest.fixture(scope="module")
def c_real(params):
    ctrl, history = train(lambda s: TrueMarket(params, seed=s), params, seed=0)
    return ctrl


def test_evaluate_matches_analytic_moments(params):
    x = optimal_holdings(params)
    r = evaluate(StaticPolicy(x), lambda: TrueMarket(params, seed=3), 20_000)
    assert set(r) == {"mean", "var", "objective"}
    assert r["objective"] == pytest.approx(r["mean"] + params.lam * r["var"])
    assert r["objective"] == pytest.approx(objective(params, x), rel=0.02)


def test_evaluate_reproducible(params):
    c = Controller.from_params(np.zeros(Controller.n_params))
    a = evaluate(c, lambda: TrueMarket(params, seed=5), 50)
    b = evaluate(c, lambda: TrueMarket(params, seed=5), 50)
    assert a == b


def test_c_real_within_2pct_of_ac_optimum(params, c_real):
    ac_obj = objective(params, optimal_holdings(params))
    c_obj = objective(params, holdings(c_real, params))
    assert c_obj <= 1.02 * ac_obj
    assert c_obj < objective(params, twap_holdings(params))


def test_c_real_monte_carlo_within_2pct_of_ac(params, c_real):
    n_paths = 20_000
    ac = evaluate(StaticPolicy(optimal_holdings(params)), lambda: TrueMarket(params, seed=11), n_paths)
    c = evaluate(c_real, lambda: TrueMarket(params, seed=11), n_paths)
    assert c["objective"] <= 1.02 * ac["objective"]


def test_train_deterministic_given_seed(params):
    f = lambda s: TrueMarket(params, seed=s)
    a, ha = train(f, params, generations=3, popsize=8, n_rollouts=2, seed=1)
    b, hb = train(f, params, generations=3, popsize=8, n_rollouts=2, seed=1)
    np.testing.assert_array_equal(a.theta, b.theta)
    assert ha == hb
