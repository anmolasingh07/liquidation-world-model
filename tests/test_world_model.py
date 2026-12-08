import numpy as np
import pandas as pd
import pytest

import ac
from market import MarketParams, TrueMarket
from world_model import DreamMarket, Ensemble, WorldModel

BUFFER_COLS = ["episode_id", "step", "t_left_frac", "x_left_frac", "last_return", "n_shares", "dS", "fill_price", "done"]


def make_buffer(params: MarketParams, n_episodes: int, seed: int, max_frac: float = 0.5) -> pd.DataFrame:
    """Random-policy transitions from TrueMarket in the buffer schema (stand-in until collect.py lands)."""
    market = TrueMarket(params, seed=seed)
    rng = np.random.default_rng(seed + 1)
    rows = []
    for ep in range(n_episodes):
        obs = market.reset()
        cap = rng.uniform(0.02, max_frac) * params.X
        done = False
        while not done:
            next_obs, fill, done, info = market.step(rng.uniform(0.0, cap))
            rows.append((ep, info["step"], *obs, info["n_shares"], info["dS"], fill, done))
            obs = next_obs
    df = pd.DataFrame(rows, columns=BUFFER_COLS).astype({"episode_id": "int64", "step": "int32"})
    return df.assign(source="random")


@pytest.fixture(scope="module")
def params():
    return MarketParams()


@pytest.fixture(scope="module")
def buffer(params):
    return make_buffer(params, 50_000, seed=0)


@pytest.fixture(scope="module")
def model(params, buffer):
    return WorldModel(params, seed=0).fit(buffer)


@pytest.fixture(scope="module")
def small_buffer(params):
    return make_buffer(params, 1_000, seed=1)


def test_learned_impact_slopes_recover_gamma_and_eta(model, params, buffer):
    """Local slopes d E[dS]/dv and d E[fill]/dv at in-range (obs, n_shares) pairs taken from the training data."""
    rows = buffer[~buffer["done"] & (buffer["n_shares"] > 0)].sample(5000, random_state=0)
    obs = rows[["t_left_frac", "x_left_frac", "last_return"]].to_numpy()
    n_lo = np.maximum(rows["n_shares"].to_numpy() - 2000.0, 0.0)
    n_hi = rows["n_shares"].to_numpy() + 2000.0
    mean_lo, mean_hi = model.predict(obs, n_lo, params.S0)[0], model.predict(obs, n_hi, params.S0)[0]
    dv = (n_hi - n_lo) / params.tau
    gamma = -np.mean((mean_hi[:, 0] - mean_lo[:, 0]) / dv) / params.tau  # E[dS] = -tau * gamma * v
    eta = -np.mean((mean_hi[:, 1] - mean_lo[:, 1]) / dv)  # E[fill] = S_prev - eta * v
    assert gamma == pytest.approx(params.gamma, rel=0.10)
    assert eta == pytest.approx(params.eta, rel=0.10)


def test_learned_noise_matches_sigma(model, params):
    _, var = model.predict(np.array([0.5, 0.5, 0.0]), 5000.0, params.S0)
    assert np.sqrt(var[0, 0]) == pytest.approx(params.sigma * np.sqrt(params.tau), rel=0.05)


def test_sample_temperature_scales_variance(model, params):
    obs, n, S = np.array([0.5, 0.5, 0.0]), 5000.0, params.S0
    mean, var = model.predict(obs, n, S)
    assert model.sample(obs, n, 0.0, S) == pytest.approx(tuple(mean[0]))
    for temp in (1.0, 4.0):
        draws = np.array([model.sample(obs, n, temp, S) for _ in range(4000)])
        assert draws[:, 0].std() == pytest.approx(np.sqrt(temp * var[0, 0]), rel=0.1)
    with pytest.raises(ValueError):
        model.sample(obs, n, -1.0, S)


def test_sample_uses_pre_trade_mid(model):
    obs, n = np.array([0.5, 0.5, 0.0]), 5000.0
    _, fill_a = model.sample(obs, n, 0.0, S_prev=100.0)
    _, fill_b = model.sample(obs, n, 0.0, S_prev=110.0)
    assert fill_b - fill_a == pytest.approx(10.0)


def test_S_prev_is_required(model, params, small_buffer):
    obs, n = np.array([0.5, 0.5, 0.0]), 5000.0
    ens = Ensemble(K=2, params=params, seed=0, epochs=1).fit(small_buffer)
    for wm in (model, ens):
        with pytest.raises(TypeError):
            wm.sample(obs, n, 1.0)
        with pytest.raises(ValueError, match="S_prev"):
            wm.sample(obs, n, 1.0, None)
        with pytest.raises(ValueError, match="S_prev"):
            wm.predict(obs, n, None)


def test_save_load_round_trip(model, params, tmp_path):
    path = tmp_path / "wm.pt"
    model.save(path)
    loaded = WorldModel.load(path)
    obs = np.array([[0.8, 0.7, 0.001], [0.3, 0.2, -0.002]])
    for a, b in zip(model.predict(obs, [1000.0, 9000.0], params.S0), loaded.predict(obs, [1000.0, 9000.0], params.S0)):
        np.testing.assert_array_equal(a, b)
    for _ in range(5):
        assert model.sample(obs[0], 3000.0, 1.0, 101.0) == loaded.sample(obs[0], 3000.0, 1.0, 101.0)


def test_fit_is_seeded(params, small_buffer):
    a = WorldModel(params, seed=3, epochs=2).fit(small_buffer)
    b = WorldModel(params, seed=3, epochs=2).fit(small_buffer.sample(frac=1.0, random_state=0))
    obs = np.array([0.5, 0.5, 0.0])
    np.testing.assert_array_equal(a.predict(obs, 4000.0, params.S0)[0], b.predict(obs, 4000.0, params.S0)[0])


def test_fit_validates_buffer(params, small_buffer):
    with pytest.raises(ValueError, match="missing"):
        WorldModel(params).fit(small_buffer.drop(columns="dS"))
    with pytest.raises(ValueError, match="steps"):
        WorldModel(params).fit(small_buffer[small_buffer["step"] != 3])


def test_ensemble(params, small_buffer, tmp_path):
    ens = Ensemble(K=3, params=params, seed=0, epochs=5).fit(small_buffer)
    obs, n = np.array([0.5, 0.5, 0.0]), 5000.0
    member_means = ens.predict_members(obs, n, params.S0)[0][:, 0]
    assert not np.allclose(member_means[0], member_means[1])

    d = ens.disagreement(obs, n)
    assert d.shape == (2,) and np.all(d > 0)
    np.testing.assert_allclose(d, member_means.std(0))
    assert ens.disagreement(np.tile(obs, (4, 1)), np.full(4, n)).shape == (4, 2)
    out_of_range = ens.disagreement(np.array([0.5, 0.5, 0.2]), 5 * params.X)
    assert np.all(out_of_range > d)

    mix_mean, mix_var = ens.predict(obs, n, params.S0)
    member_vars = ens.predict_members(obs, n, params.S0)[1][:, 0]
    np.testing.assert_allclose(mix_var[0], member_vars.mean(0) + member_means.var(0))
    assert np.all(mix_var > 0)
    assert ens.sample(obs, n, 0.0, params.S0) == pytest.approx(tuple(member_means.mean(0)))
    path = tmp_path / "ens.pt"
    ens.save(path)
    loaded = Ensemble.load(path)
    for _ in range(5):
        assert ens.sample(obs, n, 1.0, params.S0) == loaded.sample(obs, n, 1.0, params.S0)
    np.testing.assert_array_equal(ens.disagreement(obs, n), loaded.disagreement(obs, n))


def test_dream_market_interface(model, params):
    m = DreamMarket(model, temperature=1.0, params=params, seed=0)
    np.testing.assert_array_equal(m.reset(), [1.0, 1.0, 0.0])
    _, _, _, info = m.step(-10)
    assert info["n_shares"] == 0.0 and set(info) == {"n_shares", "dS", "S", "step"}
    obs, _, _, info = m.step(10 * params.X)
    assert info["n_shares"] == params.X and obs[1] == 0.0

    obs = m.reset()
    S, proceeds = params.S0, 0.0
    for k in range(1, params.N + 1):
        next_obs, fill, done, info = m.step(0.0)
        assert info["step"] == k and done == (k == params.N)
        assert info["S"] == pytest.approx(S + info["dS"])
        np.testing.assert_allclose(next_obs, [(params.N - k) / params.N, 0.0 if done else 1.0, info["dS"] / S])
        proceeds += info["n_shares"] * fill
        S = info["S"]
    assert info["n_shares"] == params.X
    assert info["cost"] == pytest.approx(params.X * params.S0 - proceeds)
    with pytest.raises(RuntimeError):
        m.step(0.0)


def test_dream_market_is_seeded(model):
    def run(seed):
        m = DreamMarket(model, temperature=1.0, seed=seed)
        return [m.step(5000.0)[1] for _ in range(model.params.N)]

    assert run(4) == run(4)
    assert run(4) != run(5)


def test_dream_market_twap_cost_close_to_almgren_chriss(model, params):
    holdings = ac.twap_holdings(params)
    m = DreamMarket(model, temperature=0.0, params=params)
    for n in ac.trades(holdings):
        _, _, done, info = m.step(n)
    assert done
    assert info["cost"] == pytest.approx(ac.expected_cost(params, holdings), rel=0.15)


def test_fit_accepts_midday_episodes(params, tmp_path):
    from collect import main
    from world_model import _pre_trade_mid

    df = main(n_rows=2000, path=tmp_path / "b.parquet", seed=0)
    assert (df.groupby("episode_id")["step"].first() > 1).any()
    S_prev = _pre_trade_mid(df.sort_values(["episode_id", "step"], kind="stable"), params.S0)
    np.testing.assert_allclose(S_prev, df["fill_price"] + params.eta * df["n_shares"] / params.tau, rtol=1e-12)
    WorldModel(params, seed=0, epochs=1).fit(df)
