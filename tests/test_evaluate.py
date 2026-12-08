import numpy as np
import pytest

import ac
from evaluate import (
    StaticSchedule,
    benchmarks,
    compare,
    decompose,
    episode_costs,
    evaluate,
    rollout,
)
from market import MarketParams, TrueMarket

P = MarketParams()


class DumpAll:
    def act(self, obs):
        return P.X


class SellFraction:
    """Synthetic adaptive policy: sell a fixed fraction of what is left each step."""

    def __init__(self, frac):
        self.frac = frac

    def act(self, obs):
        return self.frac * obs[1] * P.X


def factory(seed=0, params=P):
    return lambda: TrueMarket(params, seed=seed)


def pathwise_costs(params, holdings, n_paths, seed):
    """IS = gamma sum n_k x_k + (eta/tau) sum n_k^2 - sigma sqrt(tau) sum xi_k x_k, xi from the same RNG."""
    xi = np.random.default_rng(seed).standard_normal((n_paths, params.N))
    x = np.asarray(holdings)
    return ac.expected_cost(params, x) - params.sigma * np.sqrt(params.tau) * xi @ x[1:]


def test_static_schedule_executes_holdings():
    for h in (ac.twap_holdings(P), ac.optimal_holdings(P)):
        x, _ = rollout(StaticSchedule(P, h), TrueMarket(P, seed=3))
        np.testing.assert_allclose(x, h, atol=1e-6)


def test_static_schedule_rejects_bad_holdings():
    with pytest.raises(ValueError):
        StaticSchedule(P, np.linspace(0, P.X, P.N + 1))


def test_dump_all_is_deterministic_cost():
    r = evaluate(DumpAll(), factory(), 50)
    assert r["mean"] == pytest.approx(P.eta * P.X**2 / P.tau)
    assert r["var"] == pytest.approx(0.0, abs=1e-12)
    assert r["objective"] == pytest.approx(r["mean"] + P.lam * r["var"])


def test_evaluate_returns_contract_keys_and_ddof1():
    costs = episode_costs(SellFraction(0.2), factory(5), 30)
    r = evaluate(SellFraction(0.2), factory(5), 30)
    assert set(r) == {"mean", "var", "objective"}
    assert r["mean"] == pytest.approx(costs.mean())
    assert r["var"] == pytest.approx(costs.var(ddof=1))
    assert r["objective"] == pytest.approx(costs.mean() + P.lam * costs.var(ddof=1))


def test_lam_comes_from_market_params():
    p = MarketParams(lam=3e-6)
    costs = episode_costs(SellFraction(0.1), factory(1, p), 20)
    r = evaluate(SellFraction(0.1), factory(1, p), 20)
    assert r["objective"] == pytest.approx(costs.mean() + 3e-6 * costs.var(ddof=1))


def test_n_paths_validation():
    with pytest.raises(ValueError):
        evaluate(DumpAll(), factory(), 1)


def test_reproducible_from_factory_seed():
    a = evaluate(SellFraction(0.15), factory(11), 100)
    b = evaluate(SellFraction(0.15), factory(11), 100)
    c = evaluate(SellFraction(0.15), factory(12), 100)
    assert a == b
    assert a != c


def test_factory_called_once():
    calls = []

    def f():
        calls.append(1)
        return TrueMarket(P, seed=0)

    evaluate(DumpAll(), f, 10)
    assert len(calls) == 1


def test_common_random_numbers_exact_pathwise():
    n_paths, seed = 200, 4
    for h in (ac.twap_holdings(P), ac.optimal_holdings(P)):
        costs = episode_costs(StaticSchedule(P, h), factory(seed), n_paths)
        np.testing.assert_allclose(costs, pathwise_costs(P, h, n_paths, seed), rtol=0, atol=1e-4)


def test_crn_difference_has_low_variance():
    n = 500
    a = episode_costs(StaticSchedule(P, ac.twap_holdings(P)), factory(0), n)
    b = episode_costs(StaticSchedule(P, ac.optimal_holdings(P)), factory(0), n)
    b_indep = episode_costs(StaticSchedule(P, ac.optimal_holdings(P)), factory(1), n)
    assert np.var(a - b) < 0.2 * np.var(a - b_indep)


def test_monte_carlo_matches_analytic_moments():
    n = 20_000
    for h in (ac.twap_holdings(P), ac.optimal_holdings(P)):
        r = evaluate(StaticSchedule(P, h), factory(2), n)
        m, v = ac.expected_cost(P, h), ac.cost_variance(P, h)
        assert abs(r["mean"] - m) < 4 * np.sqrt(v / n)
        assert r["var"] == pytest.approx(v, rel=0.05)


def test_benchmarks_ac_beats_twap_and_synthetic_policies():
    b = benchmarks(P, seed=0, n_paths=4000)
    assert set(b) == {"twap", "ac"}
    assert b["ac"]["objective"] < b["twap"]["objective"]
    assert b["ac"]["analytic"] == pytest.approx(ac.objective(P, ac.optimal_holdings(P)))
    v = ac.cost_variance(P, ac.optimal_holdings(P))
    assert abs(b["ac"]["objective"] - b["ac"]["analytic"]) < 4 * np.sqrt(v / 4000) + 0.1 * P.lam * v
    synth = compare({"dump": DumpAll(), "frac": SellFraction(0.3)}, factory(0), 4000)
    for r in synth.values():
        assert r["objective"] > b["ac"]["analytic"]


def test_decompose_floats_and_dicts():
    g = decompose(c_dream=105.0, c_real=112.0, optimum=100.0)
    assert g == {"total": 12.0, "world_model": 7.0, "optimiser": 5.0}
    assert g["total"] == pytest.approx(g["world_model"] + g["optimiser"])
    g2 = decompose({"objective": 105.0}, {"objective": 112.0, "mean": 1.0}, 100.0)
    assert g2 == g


def test_decompose_perfect_world_model():
    real = evaluate(SellFraction(0.2), factory(0), 200)
    g = decompose(real, real, ac.objective(P, ac.optimal_holdings(P)))
    assert g["world_model"] == 0.0
    assert g["optimiser"] == g["total"] > 0
