import numpy as np
import pytest

from market import MarketParams, TrueMarket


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
