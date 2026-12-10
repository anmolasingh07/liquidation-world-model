"""Batched markets / controllers / rollouts give the same costs as the unbatched ones for the same seeds."""

import numpy as np
import pytest

from collect import RandomPolicy, rollout as collect_rollout
from controller import Controller, ControllerBatch
from evaluate import StaticSchedule, batch_rollout, episode_costs, rollout
from market import SQRT_FILL_NOISE, BatchTrueMarket, MarketParams, TrueMarket
from train import train
from world_model import BatchDreamMarket, DreamMarket, Ensemble, WorldModel

P = MarketParams()
C, R = 4, 3
RTOL = 1e-5


@pytest.fixture(scope="module")
def thetas():
    th = np.random.default_rng(0).normal(0.0, 0.5, (C, Controller.n_params))
    th[:, -1] -= 3.0
    return th


@pytest.fixture(scope="module")
def buffer():
    df = collect_rollout(RandomPolicy(P, seed=0), TrueMarket(P, seed=1), 200, "random")
    return df[~df["done"]]


@pytest.fixture(scope="module")
def ens(buffer):
    return Ensemble(K=3, params=P, seed=0, epochs=2).fit(buffer)


@pytest.fixture(scope="module")
def wm(buffer):
    return WorldModel(P, seed=0, epochs=2).fit(buffer)


def unbatched_costs(thetas, factory):
    return np.stack([episode_costs(Controller.from_params(th, X=P.X), factory, R) for th in thetas]).ravel()


def test_controller_batch_matches_controller(thetas):
    rng = np.random.default_rng(1)
    obs = np.column_stack([rng.random(C * R), rng.random(C * R), rng.normal(0, 0.01, C * R)])
    expected = [Controller.from_params(thetas[b // R], X=P.X).act(obs[b]) for b in range(C * R)]
    np.testing.assert_allclose(ControllerBatch(thetas, R, X=P.X).act(obs), expected, rtol=RTOL)


def test_batch_true_market_matches_true_market(thetas):
    costs = batch_rollout(ControllerBatch(thetas, R, X=P.X), TrueMarket(P, seed=7).batch(C, R))[1]
    np.testing.assert_allclose(costs, unbatched_costs(thetas, lambda: TrueMarket(P, seed=7)), rtol=RTOL)


def test_batch_true_market_holdings_match(thetas):
    hb, _ = batch_rollout(ControllerBatch(thetas[:1], 1, X=P.X), BatchTrueMarket(P, seed=3))
    h, _ = rollout(Controller.from_params(thetas[0], X=P.X), TrueMarket(P, seed=3))
    np.testing.assert_allclose(hb[0], h, rtol=RTOL, atol=1e-6)


@pytest.mark.parametrize("model", ["ens", "wm"])
@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.0])
def test_batch_dream_market_matches_dream_market(request, thetas, model, temperature):
    m = request.getfixturevalue(model)
    expected = unbatched_costs(thetas, lambda: DreamMarket(m, temperature, seed=5))
    costs = batch_rollout(ControllerBatch(thetas, R, X=P.X), DreamMarket(m, temperature, seed=5).batch(C, R))[1]
    np.testing.assert_allclose(costs, expected, rtol=RTOL)


def test_batch_dream_market_leaves_rng_like_unbatched(ens, thetas):
    m = DreamMarket(ens, 1.0, seed=5)
    for _ in range(R):
        rollout(Controller.from_params(thetas[0], X=P.X), m)
    after_unbatched = ens.rng.bit_generator.state
    BatchDreamMarket(ens, 1.0, seed=5, n_rollouts=R, n_copies=C)
    assert ens.rng.bit_generator.state == after_unbatched


def test_stacked_members_match_predict_members(ens):
    rng = np.random.default_rng(2)
    obs = np.column_stack([rng.random(64), rng.random(64), rng.normal(0, 0.01, 64)])
    n, S = rng.random(64) * 2e4, 100 + rng.normal(size=64)
    for a, b in zip(ens.predict_members_stacked(obs, n, S), ens.predict_members(obs, n, S)):
        np.testing.assert_allclose(a, b, rtol=RTOL, atol=1e-6)  # float32 summation order; dS means are ~0
    np.testing.assert_allclose(ens.disagreement_batch(obs, n), ens.disagreement(obs, n), rtol=1e-4, atol=1e-9)


def test_train_batched_matches_unbatched_on_true_market():
    f = lambda s: TrueMarket(P, seed=s)
    a, ha = train(f, P, generations=3, popsize=8, n_rollouts=4, seed=1, batched=True)
    b, hb = train(f, P, generations=3, popsize=8, n_rollouts=4, seed=1, batched=False)
    np.testing.assert_allclose(ha, hb, rtol=RTOL)
    np.testing.assert_allclose(a.theta, b.theta, rtol=RTOL)


@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.5])
def test_batch_epistemic_dream_market_matches_dream_market(ens, thetas, temperature):
    expected = unbatched_costs(thetas, lambda: DreamMarket(ens, temperature, seed=5, mode="epistemic"))
    m = DreamMarket(ens, temperature, seed=5, mode="epistemic")
    costs = batch_rollout(ControllerBatch(thetas, R, X=P.X), m.batch(C, R))[1]
    np.testing.assert_allclose(costs, expected, rtol=RTOL)


def test_epistemic_mode_uses_one_member_per_episode_and_learned_variance(ens):
    m = DreamMarket(ens, 1.0, seed=3, mode="epistemic")
    obs, S = m.reset(), m.S
    _, fill, _, info = m.step(1000.0)
    means, vars_ = ens.predict_members(obs, 1000.0, S)
    ens.rng = np.random.default_rng(3)
    member, z = ens.rng.integers(ens.K), ens.rng.standard_normal(2)
    expected = means[member, 0] + np.sqrt(vars_[member, 0]) * z
    np.testing.assert_allclose([info["dS"], fill], expected, rtol=1e-12)
    with pytest.raises(ValueError):
        DreamMarket(ens.members[0], 1.0, mode="epistemic")


@pytest.mark.parametrize("impact,intraday", [("sqrt", 0.0), ("sqrt", 2.0), ("linear", 2.0)])
def test_batch_sqrt_market_matches_true_market_exactly(thetas, impact, intraday):
    kw = {"impact": impact, "fill_noise": SQRT_FILL_NOISE, "intraday": intraday}
    batch = TrueMarket(P, seed=7, **kw).batch(C, R)
    assert (batch.impact, batch.fill_noise, batch.intraday) == (impact, SQRT_FILL_NOISE, intraday)
    costs = batch_rollout(ControllerBatch(thetas, R, X=P.X), batch)[1]
    np.testing.assert_allclose(costs, unbatched_costs(thetas, lambda: TrueMarket(P, seed=7, **kw)), rtol=RTOL)
    h = np.linspace(P.X, 0.0, P.N + 1)
    pol = StaticSchedule(P, h)
    b = BatchTrueMarket(P, seed=9, n_rollouts=5, **kw)
    _, cb = batch_rollout(type("B", (), {"act": lambda s, o: np.array([pol.act(r) for r in o])})(), b)
    np.testing.assert_array_equal(cb, episode_costs(pol, lambda: TrueMarket(P, seed=9, **kw), 5))
