import numpy as np
import pytest
import pandas as pd

import ac
from collect import RandomPolicy
from collect import rollout as collect_rollout
from evaluate import (
    StaticSchedule,
    benchmarks,
    compare,
    decompose,
    episode_costs,
    evaluate,
    plugin_ac,
    plugin_linear_sqrt,
    plugin_power,
    rollout,
    true_objective,
    summarise,
)
import ac_sqrt
from collect import main as collect_main
from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, TrueMarket, sqrt_market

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
    g = decompose(110, 102, 100)
    assert g == {"total": 10, "world_model": 8, "optimiser": 2}
    assert g["world_model"] + g["optimiser"] == g["total"]
    g2 = decompose({"objective": 110.0}, {"objective": 102.0, "mean": 1.0}, 100.0)
    assert g2 == g


def test_decompose_perfect_world_model():
    real = evaluate(SellFraction(0.2), factory(0), 200)
    g = decompose(real, real, ac.objective(P, ac.optimal_holdings(P)))
    assert g["world_model"] == 0.0
    assert g["optimiser"] == g["total"] > 0


@pytest.fixture(scope="module")
def big_buffer():
    return collect_rollout(RandomPolicy(P, seed=1), TrueMarket(P, seed=2), 5000, "random")


def test_plugin_ac_estimates_within_two_se(big_buffer):
    r = plugin_ac(big_buffer, P)
    assert r["n_rows"] == 5000 * P.N
    for k in ("gamma", "sigma", "eta"):
        err, se = abs(r["estimates"][k] - getattr(P, k)), r["se"][k]
        assert se > 0
        # TrueMarket fills carry no noise, so eta's SE is at float-rounding level; floor the bound there.
        assert err <= max(2 * se, 1e-12 * getattr(P, k)), k
    assert r["params"] == MarketParams(gamma=r["estimates"]["gamma"], sigma=r["estimates"]["sigma"], eta=r["estimates"]["eta"])
    np.testing.assert_allclose(r["holdings"], ac.optimal_holdings(r["params"]))
    np.testing.assert_allclose(r["holdings"], ac.optimal_holdings(P), atol=0.005 * P.X)


def test_plugin_ac_is_order_invariant(big_buffer):
    a = plugin_ac(big_buffer, P)
    b = plugin_ac(big_buffer.sample(frac=1.0, random_state=0), P)
    assert a["estimates"] == b["estimates"] and a["se"] == b["se"]


def test_plugin_ac_validates_buffer(big_buffer):
    with pytest.raises(ValueError):
        plugin_ac(big_buffer.drop(columns="dS"), P)
    with pytest.raises(ValueError):
        plugin_ac(big_buffer[big_buffer["step"] != 3], P)
    # Shift fills so eta_hat ~ 1e-6 < gamma_hat * tau / 2: the plug-in eta_tilde is not positive.
    low_eta = big_buffer.assign(fill_price=big_buffer["fill_price"] + big_buffer["n_shares"] * (P.eta - 1e-6) / P.tau)
    with pytest.raises(ValueError, match="eta_tilde"):
        plugin_ac(low_eta, P)


def test_benchmarks_scores_plugin_ac_on_crn_paths(big_buffer):
    n = 2000
    b = benchmarks(P, seed=0, n_paths=n, buffer=big_buffer)
    assert set(b) == {"twap", "ac", "plugin_ac", "plugin_linear_sqrt", "plugin_power"}
    plug = plugin_ac(big_buffer, P)
    assert b["plugin_ac"]["estimates"] == plug["estimates"] and b["plugin_ac"]["se"] == plug["se"]
    assert b["plugin_ac"]["analytic"] == pytest.approx(ac.objective(P, plug["holdings"]))
    assert b["plugin_ac"]["analytic"] >= b["ac"]["analytic"]
    same = episode_costs(StaticSchedule(P, plug["holdings"]), factory(0), n)
    for k in ("mean", "var", "objective"):
        assert b["plugin_ac"][k] == pytest.approx(summarise(same, P.lam)[k])
    ac_costs = episode_costs(StaticSchedule(P, ac.optimal_holdings(P)), factory(0), n)
    # CRN: plug-in and AC see the same shocks, so their per-path gap is far smaller than either cost's spread.
    assert np.std(same - ac_costs) < 0.05 * np.std(ac_costs)
    assert b["ac"]["mean"] == pytest.approx(ac_costs.mean())


@pytest.fixture(scope="module")
def sqrt_buffer():
    return collect_rollout(RandomPolicy(P, seed=1), sqrt_market(P, seed=2), 5000, "random")


def test_plugin_power_recovers_sqrt_market_within_4_se(sqrt_buffer):
    r = plugin_power(sqrt_buffer, P)
    truth = {"gamma": P.gamma, "sigma": P.sigma, "c": SQRT_C, "p": 0.5, "fill_noise": SQRT_FILL_NOISE}
    for k, v in truth.items():
        assert 0 < r["se"][k] and abs(r["estimates"][k] - v) <= 4 * r["se"][k], k
    assert r["n_rows"] == 5000 * P.N and r["n_fit"] == int((sqrt_buffer["n_shares"] > 0).sum())
    assert r["params"] == MarketParams(gamma=r["estimates"]["gamma"], sigma=r["estimates"]["sigma"])
    e = r["estimates"]
    np.testing.assert_allclose(r["holdings"], ac_sqrt.optimal_holdings(r["params"], e["c"], e["fill_noise"], e["p"]))
    np.testing.assert_allclose(r["holdings"], ac_sqrt.optimal_holdings(P), atol=0.01 * P.X)


def test_plugin_power_on_linear_market_is_plugin_ac(big_buffer):
    r, lin = plugin_power(big_buffer, P), plugin_ac(big_buffer, P)
    assert r["estimates"]["p"] == pytest.approx(1.0, abs=1e-9)
    assert r["estimates"]["c"] == pytest.approx(P.eta / P.tau, rel=1e-9)
    assert r["estimates"]["fill_noise"] < 1e-9
    np.testing.assert_allclose(r["holdings"], lin["holdings"], atol=1e-5 * P.X)


def test_plugin_linear_sqrt_fits_linear_eta(sqrt_buffer):
    r = plugin_linear_sqrt(sqrt_buffer, P)
    assert r["estimates"] == plugin_ac(sqrt_buffer, P)["estimates"]
    # OLS slope of c * sqrt(n) on n through the origin: c * sum n^1.5 / sum n^2 (+ noise)
    n = sqrt_buffer["n_shares"].to_numpy()
    assert r["estimates"]["eta"] == pytest.approx(SQRT_C * np.sum(n**1.5) / np.sum(n**2), abs=4 * r["se"]["eta"])
    np.testing.assert_allclose(r["holdings"], ac.optimal_holdings(r["params"]))


def test_plugins_accept_midday_buffer(tmp_path, sqrt_buffer):
    buf = collect_main(n_rows=3000, path=tmp_path / "b.parquet", seed=0, impact="sqrt", fill_noise=SQRT_FILL_NOISE)
    assert (buf.groupby("episode_id")["step"].first() > 1).any()
    renumbered = buf.assign(step=buf.groupby("episode_id").cumcount() + 1)
    for f in (plugin_ac, plugin_linear_sqrt, plugin_power):
        assert f(buf, P)["estimates"] == f(renumbered, P)["estimates"]
    for f in (plugin_linear_sqrt, plugin_power):
        with pytest.raises(ValueError):
            f(sqrt_buffer[sqrt_buffer["step"] != 3], P)


def test_benchmarks_sqrt_market(sqrt_buffer):
    n = 2000
    b = benchmarks(P, seed=0, n_paths=n, buffer=sqrt_buffer, impact="sqrt", fill_noise=SQRT_FILL_NOISE)
    assert set(b) == {"twap", "ac", "ac_sqrt", "plugin_ac", "plugin_linear_sqrt", "plugin_power"}
    opt = ac_sqrt.optimise(P)
    assert b["ac_sqrt"]["analytic"] == pytest.approx(opt["objective"])
    for name in b:
        assert b[name]["analytic"] >= b["ac_sqrt"]["analytic"] - 1e-6, name
    assert b["ac"]["analytic"] == pytest.approx(ac_sqrt.objective(P, ac.optimal_holdings(P)))
    assert b["plugin_power"]["analytic"] < b["plugin_linear_sqrt"]["analytic"]
    assert set(b["plugin_power"]["estimates"]) == {"gamma", "sigma", "c", "p", "fill_noise"}
    # same CRN paths: identical schedules give identical sample costs
    assert b["plugin_ac"]["mean"] == b["plugin_linear_sqrt"]["mean"]


def test_true_objective():
    h = ac.twap_holdings(P)
    assert true_objective(P, h) == ac.objective(P, h)
    assert true_objective(P, h, "linear", 0.0) == ac.objective(P, h)
    assert true_objective(P, h, "linear", 0.02) == pytest.approx(ac.objective(P, h) + P.lam * 0.02**2 * np.sum(ac.trades(h) ** 2))
    assert true_objective(P, h, "sqrt", SQRT_FILL_NOISE) == ac_sqrt.objective(P, h)


def test_plugin_power_rejects_constant_trade_sizes():
    p = MarketParams()
    rng = np.random.default_rng(0)
    m = 50
    buf = pd.DataFrame({
        "episode_id": np.arange(m), "step": np.ones(m, dtype=int), "n_shares": np.full(m, 5000.0),
        "dS": -p.gamma * 5000 + 0.5 * rng.standard_normal(m),
        "fill_price": p.S0 - 0.1 + 0.02 * rng.standard_normal(m),
    })
    with pytest.raises(ValueError, match="varying n_shares"):
        plugin_power(buf, p)


def test_benchmarks_intraday(sqrt_buffer):
    b = benchmarks(P, seed=0, n_paths=1000, buffer=sqrt_buffer, impact="sqrt", fill_noise=SQRT_FILL_NOISE, intraday=2.0)
    opt = ac_sqrt.optimise(P, intraday=2.0)
    assert b["ac_sqrt"]["analytic"] == pytest.approx(opt["objective"])
    for name in b:
        h = b[name]
        assert b[name]["analytic"] >= opt["objective"] - 1e-6, name
    tw = ac.twap_holdings(P)
    assert b["twap"]["analytic"] == pytest.approx(ac_sqrt.objective(P, tw, intraday=2.0))
    assert true_objective(P, tw, "linear", 0.0, intraday=2.0) == pytest.approx(
        ac_sqrt.objective(P, tw, c=P.eta / P.tau, fill_noise=0.0, power=1.0, intraday=2.0))
    assert true_objective(P, tw, "linear", 0.0, intraday=0.0) == ac.objective(P, tw)
