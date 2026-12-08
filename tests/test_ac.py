import numpy as np
import pytest

from ac import (
    cost_variance,
    expected_cost,
    kappa,
    eta_tilde,
    objective,
    optimal_holdings,
    trades,
    twap_holdings,
)
from market import MarketParams, TrueMarket

N_PATHS = 20_000


def simulate_static(params, holdings, n_paths, seed):
    m = TrueMarket(params, seed=seed)
    n = trades(holdings)
    costs = np.empty(n_paths)
    for i in range(n_paths):
        m.reset()
        for k in range(params.N):
            _, _, done, info = m.step(n[k])
        assert done
        costs[i] = info["cost"]
    return costs


@pytest.fixture(scope="module")
def params():
    return MarketParams()


def test_kappa_solves_equation(params):
    p, k = params, kappa(params)
    lhs = 2.0 / p.tau**2 * (np.cosh(k * p.tau) - 1.0)
    assert lhs == pytest.approx(p.lam * p.sigma**2 / eta_tilde(p), rel=1e-10)


def test_holdings_shape_and_front_loading(params):
    x = optimal_holdings(params)
    assert x.shape == (params.N + 1,)
    assert x[0] == pytest.approx(params.X) and x[-1] == 0.0
    n = trades(x)
    assert np.all(n > 0) and np.all(np.diff(n) < 0)
    assert n[0] > 2 * params.X / params.N
    assert 1.0 <= kappa(params) * params.T <= 3.0


def test_zero_risk_aversion_is_twap():
    p = MarketParams(lam=0.0)
    np.testing.assert_allclose(optimal_holdings(p), twap_holdings(p))


def test_holdings_finite_for_large_kappa_t():
    p = MarketParams(N=1000, lam=1e-4)
    assert kappa(p) * p.T > 1000
    x = optimal_holdings(p)
    assert np.all(np.isfinite(x)) and x[0] == pytest.approx(p.X) and x[-1] == 0.0
    assert np.all(np.diff(x) <= 0)
    np.testing.assert_allclose(optimal_holdings(MarketParams())[1:-1],
                               MarketParams().X * np.sinh(kappa(MarketParams()) * (20 - np.arange(1, 20)))
                               / np.sinh(kappa(MarketParams()) * 20), rtol=1e-12)


def test_analytic_ac_beats_twap_and_perturbations(params):
    x = optimal_holdings(params)
    best = objective(params, x)
    assert best < objective(params, twap_holdings(params))
    rng = np.random.default_rng(0)
    for _ in range(200):
        y = x.copy()
        y[1:-1] += rng.normal(0, 0.002 * params.X, params.N - 1)
        assert np.all(np.diff(y) <= 0)
        assert objective(params, y) > best


def test_rejects_increasing_holdings(params):
    y = twap_holdings(params)
    y[1] = params.X + 1.0
    with pytest.raises(ValueError):
        expected_cost(params, y)
    with pytest.raises(ValueError):
        cost_variance(params, y)
    z = twap_holdings(params)
    z[5] = np.nan
    with pytest.raises(ValueError):
        expected_cost(params, z)


def test_expected_cost_matches_ac_form(params):
    x = optimal_holdings(params)
    n = trades(x)
    ac_form = 0.5 * params.gamma * params.X**2 + eta_tilde(params) / params.tau * np.sum(n**2)
    assert expected_cost(params, x) == pytest.approx(ac_form, rel=1e-12)


@pytest.fixture(scope="module")
def mc_costs(params):
    # Same seed for both schedules: common random numbers sharpen the comparison.
    return {
        "ac": simulate_static(params, optimal_holdings(params), N_PATHS, seed=0),
        "twap": simulate_static(params, twap_holdings(params), N_PATHS, seed=0),
    }


def test_monte_carlo_matches_analytic(params, mc_costs):
    x = optimal_holdings(params)
    c = mc_costs["ac"]
    n = len(c)
    mean, var = c.mean(), c.var(ddof=1)
    se_mean = np.sqrt(var) / np.sqrt(n)
    se_var = var * np.sqrt(2.0 / (n - 1))
    assert abs(mean - expected_cost(params, x)) < 4 * se_mean
    assert abs(var - cost_variance(params, x)) < 4 * se_var


def test_monte_carlo_ac_beats_twap(params, mc_costs):
    def obj(c):
        return c.mean() + params.lam * c.var(ddof=1)

    assert obj(mc_costs["ac"]) < obj(mc_costs["twap"])
