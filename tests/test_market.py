import numpy as np
import pytest

from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, TrueMarket, fill_noise_rng, sqrt_market, volume_profile


def test_reset_obs():
    m = TrueMarket(MarketParams(), seed=0)
    obs = m.reset()
    assert obs.dtype == np.float64
    np.testing.assert_array_equal(obs, [1.0, 1.0, 0.0])


def test_eta_tilde_must_be_positive():
    with pytest.raises(AssertionError):
        MarketParams(eta=1e-6, gamma=1e-5)


def test_seed_determinism():
    a, b = TrueMarket(seed=7), TrueMarket(seed=7)
    for _ in range(20):
        ra, rb = a.step(5000), b.step(5000)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1] == rb[1]


def test_deterministic_dynamics_and_cost():
    p = MarketParams(sigma=0.0)
    m = TrueMarket(p, seed=0)
    m.reset()
    n = 5000.0
    obs, fill, done, info = m.step(n)
    assert fill == pytest.approx(p.S0 - p.eta * n / p.tau)
    assert info["dS"] == pytest.approx(-p.tau * p.gamma * n / p.tau)
    assert info["S"] == pytest.approx(p.S0 - p.gamma * n)
    np.testing.assert_allclose(obs, [(p.N - 1) / p.N, (p.X - n) / p.X, -p.gamma * n / p.S0])
    assert not done

    m.reset()
    proceeds, S = 0.0, p.S0
    for _ in range(p.N):
        obs, fill, done, info = m.step(n)
        assert fill == pytest.approx(S - p.eta * n)
        S -= p.gamma * n
        proceeds += n * fill
    assert done
    assert info["cost"] == pytest.approx(p.X * p.S0 - proceeds)


def test_clipping_and_forced_final_sale():
    p = MarketParams()
    m = TrueMarket(p, seed=1)
    m.reset()
    _, _, _, info = m.step(-10)
    assert info["n_shares"] == 0.0
    _, _, _, info = m.step(10 * p.X)
    assert info["n_shares"] == p.X
    m.reset()
    for _ in range(p.N - 1):
        obs, _, done, _ = m.step(0)
        assert not done
    obs, _, done, info = m.step(0)
    assert done
    assert info["n_shares"] == p.X
    np.testing.assert_allclose(obs[:2], [0.0, 0.0])
    with pytest.raises(RuntimeError):
        m.step(0)


def test_default_reset_unchanged():
    """reset() and reset(1.0, N) give the exact full-day episode, matching a hand-rolled simulation."""
    p = MarketParams()
    a, b = TrueMarket(p, seed=3), TrueMarket(p, seed=3)
    rng = np.random.default_rng(3)
    for _ in range(3):
        oa, ob = a.reset(), b.reset(1.0, p.N)
        np.testing.assert_array_equal(oa, [1.0, 1.0, 0.0])
        np.testing.assert_array_equal(oa, ob)
        S, x, proceeds = p.S0, p.X, 0.0
        for k in range(1, p.N + 1):
            ra, rb = a.step(3000.0), b.step(3000.0)
            n = x if k == p.N else 3000.0
            fill = S - p.eta * n / p.tau
            dS = p.sigma * np.sqrt(p.tau) * rng.standard_normal() - p.tau * p.gamma * n / p.tau
            S, x, proceeds = S + dS, x - n, proceeds + n * fill
            assert ra[1] == rb[1] == fill and ra[3]["dS"] == rb[3]["dS"] == dS
        assert ra[2] and ra[3]["cost"] == rb[3]["cost"] == p.X * p.S0 - proceeds


def test_midday_reset():
    p = MarketParams(sigma=0.0)
    m = TrueMarket(p, seed=0)
    obs = m.reset(x_frac=0.4, steps_left=5)
    np.testing.assert_allclose(obs, [5 / p.N, 0.4, 0.0])
    proceeds = 0.0
    for i in range(5):
        obs, fill, done, info = m.step(1000.0)
        assert info["step"] == p.N - 5 + i + 1
        assert done == (i == 4)
        proceeds += info["n_shares"] * fill
    assert info["n_shares"] == pytest.approx(0.4 * p.X - 4000.0)
    assert info["cost"] == pytest.approx(0.4 * p.X * p.S0 - proceeds)
    np.testing.assert_allclose(obs[:2], [0.0, 0.0])
    with pytest.raises(RuntimeError):
        m.step(0)
    obs = m.reset(x_frac=0.2, steps_left=1)
    obs, _, done, info = m.step(0)
    assert done and info["n_shares"] == pytest.approx(0.2 * p.X)


@pytest.mark.parametrize("kwargs", [{"x_frac": -0.1}, {"x_frac": 1.5}, {"steps_left": 0}, {"steps_left": 21}, {"steps_left": 2.5}])
def test_reset_validation(kwargs):
    with pytest.raises(ValueError):
        TrueMarket().reset(**kwargs)


def test_reset_last_return():
    p = MarketParams()
    m = TrueMarket(p, seed=0)
    np.testing.assert_array_equal(m.reset(0.5, 7, last_return=0.003), [7 / p.N, 0.5, 0.003])
    _, _, _, info = m.step(1000.0)
    np.testing.assert_array_equal(m.reset(), [1.0, 1.0, 0.0])


def test_default_arguments_are_the_linear_market():
    p = MarketParams()
    a, b = TrueMarket(p, seed=5), TrueMarket(p, seed=5, impact="linear", fill_noise=0.0)
    assert a.impact == "linear" and a.fill_noise == 0.0 and a.fill_rng is None
    for _ in range(2):
        a.reset(), b.reset()
        for _ in range(p.N):
            ra, rb = a.step(4000.0), b.step(4000.0)
            assert ra[1] == rb[1] and ra[3]["dS"] == rb[3]["dS"]
        assert ra[3]["cost"] == rb[3]["cost"]


def test_sqrt_impact_deterministic_dynamics():
    p = MarketParams(sigma=0.0)
    m = TrueMarket(p, seed=0, impact="sqrt")
    S, proceeds = p.S0, 0.0
    for k in range(p.N):
        n = 5000.0
        _, fill, done, info = m.step(n)
        assert fill == pytest.approx(S - SQRT_C * np.sqrt(n))
        assert info["dS"] == pytest.approx(-p.gamma * n)
        S += info["dS"]
        proceeds += n * fill
    assert done and info["cost"] == pytest.approx(p.X * p.S0 - proceeds)
    assert SQRT_C * np.sqrt(5000.0) == pytest.approx(p.eta * 5000.0)  # sqrt and linear agree at TWAP pace


def test_fill_noise_has_its_own_stream():
    p = MarketParams()
    quiet = TrueMarket(p, seed=2, impact="sqrt")
    noisy = TrueMarket(p, seed=2, impact="sqrt", fill_noise=SQRT_FILL_NOISE)
    eps = fill_noise_rng(2).standard_normal(2 * p.N)
    i = 0
    for _ in range(2):
        quiet.reset(), noisy.reset()
        for _ in range(p.N):
            rq, rn = quiet.step(3000.0), noisy.step(3000.0)
            assert rq[3]["dS"] == rn[3]["dS"]  # price shocks unchanged by fill noise
            assert rn[1] - rq[1] == pytest.approx(SQRT_FILL_NOISE * eps[i], abs=1e-12)
            i += 1


def test_sqrt_market_helper_and_validation():
    m = sqrt_market(seed=4)
    assert (m.impact, m.fill_noise, m.c, m.seed) == ("sqrt", SQRT_FILL_NOISE, SQRT_C, 4)
    with pytest.raises(ValueError):
        TrueMarket(impact="cubic")
    with pytest.raises(ValueError):
        TrueMarket(impact="sqrt", fill_noise=-0.1)
    with pytest.raises(ValueError):
        TrueMarket(impact="sqrt", c=0.0)


def test_volume_profile():
    np.testing.assert_array_equal(volume_profile(20), np.ones(20))
    v = volume_profile(20, 2.0)
    k = np.arange(1, 21)
    raw = 1 + 2.0 * ((k - 10.5) / 9.5) ** 2
    np.testing.assert_allclose(v, raw / raw.mean(), rtol=1e-15)
    assert v.mean() == pytest.approx(1.0) and np.allclose(v, v[::-1]) and v[0] > 1 > v[9]
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            TrueMarket(intraday=bad)
        with pytest.raises(ValueError):
            volume_profile(20, bad)


def test_intraday_zero_is_unchanged():
    for kw in ({}, {"impact": "sqrt", "fill_noise": SQRT_FILL_NOISE}):
        a, b = TrueMarket(seed=3, **kw), TrueMarket(seed=3, **kw, intraday=0.0)
        for k in range(MarketParams().N):
            ra, rb = a.step(3000.0 + 100 * k), b.step(3000.0 + 100 * k)
            assert ra[1] == rb[1] and ra[3]["dS"] == rb[3]["dS"]


@pytest.mark.parametrize("impact", ["sqrt", "linear"])
def test_intraday_impact_uses_participation(impact):
    p = MarketParams(sigma=0.0)
    V = volume_profile(p.N, 2.0)
    m = TrueMarket(p, seed=0, impact=impact, intraday=2.0)
    m.reset(x_frac=0.5, steps_left=5)  # mid-day: steps 16..20 use V_16..V_20
    S = p.S0
    for k in range(p.N - 4, p.N + 1):
        _, fill, _, info = m.step(4000.0)
        n = info["n_shares"]
        imp = SQRT_C * np.sqrt(n / V[k - 1]) if impact == "sqrt" else p.eta * n / p.tau / V[k - 1]
        assert info["step"] == k and fill == pytest.approx(S - imp, rel=1e-14)
        S = info["S"]
