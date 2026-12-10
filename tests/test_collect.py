import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import collect

from collect import SCHEMA, RandomPolicy, append_episodes, coverage, main, main_sqrt, random_starts, rollout
from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, TrueMarket, fill_noise_rng, volume_profile

ARROW_TYPES = {
    "episode_id": pa.int64(),
    "step": pa.int32(),
    "t_left_frac": pa.float64(),
    "x_left_frac": pa.float64(),
    "last_return": pa.float64(),
    "n_shares": pa.float64(),
    "dS": pa.float64(),
    "fill_price": pa.float64(),
    "done": pa.bool_(),
}


@pytest.fixture
def buffer(tmp_path):
    path = tmp_path / "data" / "buffer.parquet"
    main(n_rows=1000, path=path, seed=0)
    return path


def test_parquet_schema(buffer):
    schema = pq.read_schema(buffer)
    assert schema.names == list(SCHEMA)
    for name, typ in ARROW_TYPES.items():
        assert schema.field(name).type == typ, name
    assert pa.types.is_string(schema.field("source").type) or pa.types.is_large_string(schema.field("source").type)


def test_rows_and_episode_structure(buffer):
    p = MarketParams()
    df = pd.read_parquet(buffer)
    assert len(df) == 1000
    assert (df["source"] == "random").all()
    lengths = df.groupby("episode_id").size()
    assert set(lengths) == {1, 2}
    for _, ep in df.groupby("episode_id"):
        L = len(ep)
        steps_left = round(ep["t_left_frac"].iloc[0] * p.N)
        first = p.N - steps_left + 1
        assert L == min(steps_left, 2)
        assert ep["step"].tolist() == list(range(first, first + L))
        assert ep["done"].tolist() == [k == p.N for k in range(first, first + L)]
        x0 = ep["x_left_frac"].iloc[0]
        assert 0.0 < x0 <= 1.0
        if steps_left == p.N:
            assert ep["last_return"].iloc[0] == 0.0
        if ep["done"].iloc[-1]:
            assert ep["n_shares"].sum() == pytest.approx(x0 * p.X)
        np.testing.assert_allclose(ep["t_left_frac"], (steps_left - np.arange(L)) / p.N)
        # obs before step k+1 is consistent with step k's transition
        x_next = ep["x_left_frac"].to_numpy()[:-1] - ep["n_shares"].to_numpy()[:-1] / p.X
        np.testing.assert_allclose(ep["x_left_frac"].to_numpy()[1:], x_next, atol=1e-12)
        S_prev = p.S0 + np.concatenate([[0.0], np.cumsum(ep["dS"].to_numpy())[:-1]])
        np.testing.assert_allclose(ep["last_return"].to_numpy()[1:], ep["dS"].to_numpy()[:-1] / S_prev[:-1])
        np.testing.assert_allclose(ep["fill_price"], S_prev - p.eta * ep["n_shares"] / p.tau)


def test_random_starts():
    p = MarketParams()
    starts = random_starts(5003, p, seed=0, max_steps=2)
    assert sum(min(s, 2) for _, s, _ in starts) == 5003
    xs, steps, rets = (np.array(v) for v in zip(*starts))
    assert xs.min() > 0.0 and xs.max() <= 1.0
    assert steps.min() >= 1 and steps.max() <= p.N
    assert set(steps[:-1]) == set(range(1, p.N + 1))
    assert (rets[steps == p.N] == 0.0).all()
    mid = rets[steps < p.N]
    assert abs(mid.mean()) < 4 * p.sigma / p.S0 / np.sqrt(len(mid))
    assert np.std(mid) == pytest.approx(p.sigma * np.sqrt(p.tau) / p.S0, rel=0.05)
    assert random_starts(5003, p, seed=0, max_steps=2) == starts
    assert sum(s for _, s, _ in random_starts(777, p, seed=1)) == 777


def test_midday_first_row_return(buffer):
    p = MarketParams()
    df = pd.read_parquet(buffer)
    first = df.groupby("episode_id").head(1)
    mid = first[first["t_left_frac"] < 1.0]
    assert (mid["last_return"] != 0.0).all()


def test_random_policy_caps(buffer):
    p = MarketParams()
    df = pd.read_parquet(buffer)
    voluntary = df[~df["done"]]
    assert (voluntary["n_shares"] >= 0).all()
    assert (voluntary["n_shares"] <= 0.10 * p.X + 1e-9).all()
    steps_left = voluntary["t_left_frac"] * p.N
    assert (voluntary["n_shares"] <= 2 * voluntary["x_left_frac"] * p.X / steps_left + 1e-9).all()
    # the cap actually binds sometimes, otherwise the test is vacuous
    assert (np.isclose(voluntary["n_shares"], 0.10 * p.X)).any()


def test_random_policy_act():
    p = MarketParams()
    pol = RandomPolicy(p, seed=3)
    for t_frac in [1.0, 0.5, 0.1, 0.05]:
        steps_left = t_frac * p.N
        for x_frac in [1.0, 0.5, 0.06, 0.01, 0.0]:
            acts = [pol.act(np.array([t_frac, x_frac, 0.0])) for _ in range(200)]
            assert all(0.0 <= a <= min(0.10 * p.X, 2 * x_frac * p.X / steps_left) for a in acts)


def test_random_policy_uniform_sizing():
    p = MarketParams()
    pol = RandomPolicy(p, seed=0, max_frac=0.35, sizing="uniform")
    for t_frac in [1.0, 0.5, 0.05]:
        for x_frac in [1.0, 0.2]:
            acts = np.array([pol.act(np.array([t_frac, x_frac, 0.0])) for _ in range(20000)])
            hi = min(x_frac, 0.35) * p.X
            assert acts.min() >= 0.0 and acts.max() <= hi and acts.mean() == pytest.approx(hi / 2, rel=0.02)
    with pytest.raises(ValueError):
        RandomPolicy(p, sizing="twap")


def test_random_policy_twap_pace_uncapped():
    p = MarketParams()
    pol = RandomPolicy(p, seed=0, max_frac=1.0)
    acts = [pol.act(np.array([1.0, 1.0, 0.0])) for _ in range(20000)]
    assert np.mean(acts) == pytest.approx(p.X / p.N, rel=0.02)


def test_append_episodes_continues_ids(buffer):
    before = pd.read_parquet(buffer)
    new = append_episodes(RandomPolicy(seed=1), 5, "twap", buffer)
    after = pd.read_parquet(buffer)
    assert len(after) == len(before) + len(new)
    first = int(before["episode_id"].max()) + 1
    assert sorted(new["episode_id"].unique()) == list(range(first, first + 5))
    assert (after["episode_id"].iloc[: len(before)] == before["episode_id"]).all()
    assert set(after["source"]) == {"random", "twap"}
    assert dict(after.dtypes.astype(str)) == SCHEMA
    # fresh noise by default: new episodes do not replay episode 0's price path
    ep0 = before[before["episode_id"] == 0]["dS"].to_numpy()
    assert not np.allclose(new[new["episode_id"] == first]["dS"].to_numpy()[: len(ep0)], ep0)


def test_append_creates_buffer(tmp_path):
    path = tmp_path / "new" / "buf.parquet"
    new = append_episodes(RandomPolicy(seed=0), 2, "random", path)
    assert path.exists() and new["episode_id"].tolist()[0] == 0


def test_deterministic(tmp_path):
    a = main(n_rows=300, path=tmp_path / "a.parquet", seed=4)
    b = main(n_rows=300, path=tmp_path / "b.parquet", seed=4)
    pd.testing.assert_frame_equal(a, b)


def test_rollout_matches_market():
    p = MarketParams()
    df = rollout(RandomPolicy(p, seed=0), TrueMarket(p, seed=0), 1, "random")
    m, pol = TrueMarket(p, seed=0), RandomPolicy(p, seed=0)
    obs = m.reset()
    for row in df.itertuples():
        obs, fill, done, info = m.step(pol.act(obs))
        assert row.fill_price == fill and row.dS == info["dS"] and row.done == done


def test_main_uses_distinct_policy_and_market_seeds(tmp_path, monkeypatch):
    seeds = {}
    monkeypatch.setattr(collect, "RandomPolicy", lambda p, seed, **kw: seeds.setdefault("policy", seed) and RandomPolicy(p, seed, **kw))
    monkeypatch.setattr(collect, "TrueMarket", lambda p, seed, **kw: seeds.setdefault("market", seed) and TrueMarket(p, seed, **kw))
    main(n_rows=20, path=tmp_path / "b.parquet", seed=0)
    assert seeds["policy"] != seeds["market"]


def test_failed_write_keeps_old_buffer(buffer, monkeypatch):
    before = pd.read_parquet(buffer)

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError):
        main(n_rows=30, path=buffer)
    with pytest.raises(OSError):
        append_episodes(RandomPolicy(seed=1), 3, "random", buffer)
    monkeypatch.undo()
    pd.testing.assert_frame_equal(pd.read_parquet(buffer), before)


def test_main_sqrt_same_design_as_main(tmp_path):
    lin = main(n_rows=2000, path=tmp_path / "lin.parquet", seed=0, max_frac=0.35, sizing="uniform")
    sq = main_sqrt(n_rows=2000, path=tmp_path / "sqrt.parquet", seed=0)
    pd.testing.assert_frame_equal(sq, pd.read_parquet(tmp_path / "sqrt.parquet").astype(SCHEMA))
    assert len(sq) == 2000 and (sq["source"] == "random").all()
    # same seeds and cap: same starts, trades and price shocks; only the fills differ
    pd.testing.assert_frame_equal(sq.drop(columns="fill_price"), lin.drop(columns="fill_price"))
    V = volume_profile(MarketParams().N, 2.0)[sq["step"].to_numpy() - 1]
    S_prev = sq["dS"].groupby(sq["episode_id"]).shift(1, fill_value=100.0).groupby(sq["episode_id"]).cumsum()
    noise = (sq["fill_price"] - (S_prev - SQRT_C * np.sqrt(sq["n_shares"] / V))) / SQRT_FILL_NOISE
    assert abs(noise.mean()) < 4 / np.sqrt(len(sq)) and noise.std() == pytest.approx(1.0, abs=0.08)
    live = sq.loc[~sq["done"], "n_shares"]
    assert live.max() <= 0.35 * MarketParams().X + 1e-9 and live.max() > 0.10 * MarketParams().X
    # the defaults are the 10%-cap linear buffer
    pd.testing.assert_frame_equal(main(n_rows=2000, path=tmp_path / "d.parquet", seed=0),
                                  main(n_rows=2000, path=tmp_path / "e.parquet", seed=0, intraday=0.0, max_frac=0.10))
    cov = coverage(sq, max_frac=0.35)
    assert cov["cap_share"] == pytest.approx(np.isclose(live, 0.35 * MarketParams().X).mean())
    # uniform sizing: large trades at the open too
    assert cov["big_trade_rows"][-1] > 0


def test_coverage_counts(tmp_path):
    df = main(n_rows=3000, path=tmp_path / "b.parquet", seed=0)
    cov = coverage(df)
    p = MarketParams()
    assert cov["rows"] == 3000 and cov["cells"].shape == (p.N, 20) and cov["cells"].sum() == 3000
    assert cov["episodes"] == df["episode_id"].nunique() and cov["done_rows"] == int(df["done"].sum())
    full = df[df["t_left_frac"] == 1.0]
    assert cov["cells"][p.N - 1].sum() == len(full)
    assert 0.0 <= cov["cap_share"] <= 1.0
    assert cov["trade_cells"].shape == (p.N, 20) and (cov["trade_cells"].sum(axis=1) == cov["cells"].sum(axis=1)).all()
    u = df["n_shares"] / p.X
    assert cov["big_trade_rows"][p.N - 1] == int(((df["t_left_frac"] == 1.0) & (u > 0.25)).sum())
    assert cov["big_trade_rows"].sum() == int((u > 0.25).sum())
    assert cov["trade_cells"][:, 0].sum() == int((u < 0.05).sum())
