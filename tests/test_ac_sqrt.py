import numpy as np
import pytest

import ac
import ac_sqrt
from evaluate import StaticSchedule, batch_rollout
from market import SQRT_C, SQRT_FILL_NOISE, BatchTrueMarket, MarketParams

P = MarketParams()
N_PATHS = 20_000


class StaticBatch:
    def __init__(self, holdings):
        self.pol = StaticSchedule(P, holdings)

    def act(self, obs):
        return np.array([self.pol.act(o) for o in obs])


def schedules():
    back = P.X * (1.0 - (np.arange(P.N + 1) / P.N) ** 2)  # back loaded
    return {
        "twap": ac.twap_holdings(P),
        "ac_linear": ac.optimal_holdings(P),
        "sqrt_opt": ac_sqrt.optimal_holdings(P),
        "back_loaded": back,
    }


@pytest.fixture(scope="module")
def mc_costs():
    out = {}
    for name, h in schedules().items():
        m = BatchTrueMarket(P, seed=11, n_rollouts=N_PATHS, impact="sqrt", fill_noise=SQRT_FILL_NOISE)
        out[name] = batch_rollout(StaticBatch(h), m)[1]
    return out


@pytest.mark.parametrize("name", list(schedules()))
def test_monte_carlo_matches_exact_moments_within_4_se(mc_costs, name):
    h, costs = schedules()[name], mc_costs[name]
    n = len(costs)
    mean, var = ac_sqrt.expected_cost(P, h), ac_sqrt.cost_variance(P, h)
    d2 = (costs - costs.mean()) ** 2
    s2 = costs.var(ddof=1)
    se_mean, se_var = np.sqrt(s2 / n), np.sqrt(np.mean((d2 - d2.mean()) ** 2) / n)
    assert abs(costs.mean() - mean) < 4 * se_mean
    assert abs(s2 - var) < 4 * se_var
    assert ac_sqrt.objective(P, h) == pytest.approx(mean + P.lam * var)


def test_moment_formulas_by_hand():
    h = schedules()["back_loaded"]
    n, x = ac.trades(h), h[1:]
    assert ac_sqrt.expected_cost(P, h) == pytest.approx(P.gamma * np.sum(n * x) + SQRT_C * np.sum(n**1.5))
    assert ac_sqrt.cost_variance(P, h) == pytest.approx(P.sigma**2 * P.tau * np.sum(x**2) + SQRT_FILL_NOISE**2 * np.sum(n**2))
    # no fill noise: variance is the AC price-risk term; power 1 with c = eta / tau: AC expected cost
    assert ac_sqrt.cost_variance(P, h, fill_noise=0.0) == pytest.approx(ac.cost_variance(P, h))
    assert ac_sqrt.expected_cost(P, h, c=P.eta / P.tau, power=1.0) == pytest.approx(ac.expected_cost(P, h))


def test_rejects_non_static_schedules():
    bad = ac.twap_holdings(P).copy()
    bad[3] = bad[2] + 1.0
    for f in (ac_sqrt.expected_cost, ac_sqrt.cost_variance, ac_sqrt.objective):
        with pytest.raises(ValueError):
            f(P, bad)
        with pytest.raises(ValueError):
            f(P, ac.twap_holdings(P)[:-1])


def test_optimum_is_a_static_schedule_and_beats_alternatives():
    out = ac_sqrt.optimise(P)
    assert out["success"]
    h = out["holdings"]
    assert h.shape == (P.N + 1,) and h[0] == P.X and h[-1] == 0.0 and np.all(np.diff(h) <= 0)
    obj = out["objective"]
    assert obj == ac_sqrt.objective(P, h)
    assert obj < ac_sqrt.objective(P, ac.optimal_holdings(P)) < ac_sqrt.objective(P, ac.twap_holdings(P))
    rng = np.random.default_rng(0)
    n = ac.trades(h)
    for _ in range(200):
        m = np.maximum(n * np.exp(rng.normal(0, 0.05, P.N)), 0.0)
        m *= P.X / m.sum()
        alt = np.concatenate([[P.X], P.X - np.cumsum(m)])
        alt[-1] = 0.0
        assert ac_sqrt.objective(P, alt) >= obj


def test_optimum_satisfies_kkt():
    """Interior optimum on the simplex: d objective / d n_k is the same for every k."""
    h = ac_sqrt.optimal_holdings(P)
    n = ac.trades(h)
    assert np.all(n > 0)
    eps = 1e-3
    grad = []
    for k in range(P.N):
        def obj_with(dn):
            m = n.copy()
            m[k] += dn
            x = np.concatenate([[P.X + dn], P.X + dn - np.cumsum(m)])
            x[-1] = 0.0
            g = P.gamma * np.sum(m * x[1:]) + SQRT_C * np.sum(m**1.5)
            v = P.sigma**2 * P.tau * np.sum(x[1:] ** 2) + SQRT_FILL_NOISE**2 * np.sum(m**2)
            return g + P.lam * v
        grad.append((obj_with(eps) - obj_with(-eps)) / (2 * eps))
    grad = np.array(grad)
    assert np.ptp(grad) < 1e-6 * np.abs(grad).mean() + 1e-7


def test_optimum_independent_of_start_and_deterministic():
    a = ac_sqrt.optimise(P)
    b = ac_sqrt.optimise(P, x0=ac.twap_holdings(P))
    np.testing.assert_allclose(a["holdings"], b["holdings"], atol=1e-3 * P.X)
    assert a["objective"] == pytest.approx(b["objective"], rel=1e-9)
    np.testing.assert_array_equal(a["holdings"], ac_sqrt.optimise(P)["holdings"])


def test_power_one_recovers_almgren_chriss():
    h = ac_sqrt.optimal_holdings(P, c=P.eta / P.tau, fill_noise=0.0, power=1.0)
    np.testing.assert_allclose(h, ac.optimal_holdings(P), atol=1e-6 * P.X)


def test_optimise_escapes_twap_stationary_point_in_nonconvex_case():
    p = MarketParams(gamma=2e-5, lam=0.0)
    out = ac_sqrt.optimise(p)
    sale = np.r_[p.X, np.zeros(p.N)]
    assert out["success"]
    assert out["objective"] <= ac_sqrt.objective(p, sale) * (1 + 1e-9)
    assert out["objective"] < ac_sqrt.objective(p, ac.twap_holdings(p))


A = 2.0


@pytest.fixture(scope="module")
def mc_intraday():
    out = {}
    for name, h in schedules().items():
        m = BatchTrueMarket(P, seed=13, n_rollouts=N_PATHS, impact="sqrt", fill_noise=SQRT_FILL_NOISE, intraday=A)
        out[name] = batch_rollout(StaticBatch(h), m)[1]
    h = ac_sqrt.optimal_holdings(P, intraday=A)
    m = BatchTrueMarket(P, seed=13, n_rollouts=N_PATHS, impact="sqrt", fill_noise=SQRT_FILL_NOISE, intraday=A)
    out["intraday_opt"] = (h, batch_rollout(StaticBatch(h), m)[1])
    return out


@pytest.mark.parametrize("name", list(schedules()) + ["intraday_opt"])
def test_intraday_monte_carlo_matches_exact_moments_within_4_se(mc_intraday, name):
    if name == "intraday_opt":
        h, costs = mc_intraday[name]
    else:
        h, costs = schedules()[name], mc_intraday[name]
    n = len(costs)
    mean, var = ac_sqrt.expected_cost(P, h, intraday=A), ac_sqrt.cost_variance(P, h)
    d2 = (costs - costs.mean()) ** 2
    s2 = costs.var(ddof=1)
    assert abs(costs.mean() - mean) < 4 * np.sqrt(s2 / n)
    assert abs(s2 - var) < 4 * np.sqrt(np.mean((d2 - d2.mean()) ** 2) / n)


def test_intraday_formula_and_optimum():
    from market import volume_profile

    h = schedules()["back_loaded"]
    n, x = ac.trades(h), h[1:]
    V = volume_profile(P.N, A)
    assert ac_sqrt.expected_cost(P, h, intraday=A) == pytest.approx(
        P.gamma * np.sum(n * x) + SQRT_C * np.sum(n**1.5 / np.sqrt(V)))
    assert ac_sqrt.expected_cost(P, h, intraday=0.0) == ac_sqrt.expected_cost(P, h)
    out = ac_sqrt.optimise(P, intraday=A)
    assert out["success"] and out["objective"] == ac_sqrt.objective(P, out["holdings"], intraday=A)
    for other in (ac_sqrt.optimal_holdings(P), ac.optimal_holdings(P), ac.twap_holdings(P)):
        assert out["objective"] < ac_sqrt.objective(P, other, intraday=A)
    # trades more where volume is high: the last trade is larger than in the flat-volume optimum
    assert ac.trades(out["holdings"])[-1] > ac.trades(ac_sqrt.optimal_holdings(P))[-1]
    # local optimality: moving shares between any two trades does not lower the objective
    n = ac.trades(out["holdings"])
    for i in range(P.N):
        for j in range(P.N):
            if i != j:
                m = n.copy()
                d = min(10.0, m[j])
                m[i] += d
                m[j] -= d
                h = np.r_[P.X, P.X - np.cumsum(m)]
                h[-1] = 0.0
                assert ac_sqrt.objective(P, h, intraday=A) >= out["objective"] - 1e-6


def test_intraday_optimum_finds_mid_day_single_sale():
    # intraday < 0 peaks volume mid-day; with strong permanent impact the best sale is all in one later period.
    p = MarketParams(gamma=1e-5)
    singles = [np.concatenate([np.full(j + 1, p.X), np.zeros(p.N - j)]) for j in range(p.N)]
    best = min(ac_sqrt.objective(p, x, intraday=-0.5) for x in singles)
    out = ac_sqrt.optimise(p, intraday=-0.5)
    assert out["success"] and out["objective"] <= best * (1 + 1e-9)
