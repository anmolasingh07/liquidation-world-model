import numpy as np
import pandas as pd
import pytest

from collect import RandomPolicy, rollout as collect_rollout
from controller import Controller
from evaluate import evaluate
from market import MarketParams, TrueMarket
from run_experiment import ExplorePolicy, PenalisedDreamMarket, done_row_audit, impact_slopes, sign_test_p, t_tail_2sided
from world_model import DreamMarket, Ensemble

P = MarketParams()


@pytest.fixture(scope="module")
def ens():
    df = collect_rollout(RandomPolicy(P, seed=0), TrueMarket(P, seed=1), 100, "random")
    return Ensemble(K=2, params=P, seed=0, epochs=2).fit(df[~df["done"]])


class _Twap:
    def act(self, obs):
        return obs[1] * P.X / max(round(obs[0] * P.N), 1)


def test_beta_zero_matches_dream_market(ens):
    a = evaluate(_Twap(), lambda: PenalisedDreamMarket(ens, 1.0, 0.0, seed=3), 5)
    b = evaluate(_Twap(), lambda: DreamMarket(ens, 1.0, seed=3), 5)
    assert a == b


def test_penalty_is_positive_and_added_to_cost(ens):
    infos = []
    for make in (lambda: DreamMarket(ens, 1.0, seed=3), lambda: PenalisedDreamMarket(ens, 1.0, 2.0, seed=3)):
        m = make()  # built right before use: DreamMarket reseeds the shared ensemble RNG
        obs, done = m.reset(), False
        while not done:
            obs, _, done, info = m.step(_Twap().act(obs))
        infos.append(info)
    assert infos[1]["penalty"] > 0
    assert infos[1]["cost"] == pytest.approx(infos[0]["cost"] + infos[1]["penalty"])


class _Linear:
    """Exact AC impact at temperature 0."""

    def sample(self, obs, n, temperature, S_prev):
        return -P.gamma * n, S_prev - P.eta * n / P.tau


def test_impact_slopes_recover_linear_truth():
    s = impact_slopes(_Linear())
    for tag in ("0_50", "0_10"):
        assert s[f"gamma_{tag}"] == pytest.approx(P.gamma)
        assert s[f"eta_{tag}"] == pytest.approx(P.eta)


def test_batched_penalised_matches_unbatched(ens):
    from controller import ControllerBatch
    from evaluate import batch_rollout, episode_costs
    from run_experiment import BatchPenalisedDreamMarket

    th = np.zeros(Controller.n_params)
    th[-1] = -3.0
    expected = episode_costs(Controller.from_params(th), lambda: PenalisedDreamMarket(ens, 1.0, 2.0, seed=3), 4)
    got = batch_rollout(ControllerBatch(th, 4), PenalisedDreamMarket(ens, 1.0, 2.0, seed=3).batch(1, 4))[1]
    np.testing.assert_allclose(got, expected, rtol=1e-5)


def test_explore_policy_scales_trades_and_caps_at_remaining():
    obs = np.array([0.5, 0.3, 0.0])
    ex = ExplorePolicy(_Twap(), seed=4, X=P.X)
    acts = np.array([ex.act(obs) for _ in range(500)])
    base = _Twap().act(obs)
    assert acts.min() >= 0.5 * base and acts.max() <= 1.5 * base
    big = ExplorePolicy(type("All", (), {"act": lambda self, o: 10 * o[1] * P.X})(), seed=4, X=P.X)
    assert big.act(obs) == pytest.approx(0.3 * P.X)


def test_done_row_audit_matches_true_market_formulas():
    df = collect_rollout(RandomPolicy(P, seed=0), TrueMarket(P, seed=1), 200, "random")
    a = done_row_audit(df)
    for tag in ("done_false", "done_true"):
        assert a[tag]["fill_resid_maxabs"] < 1e-9
        assert abs(a[tag]["dS_resid_mean"]) < 4 * a[tag]["dS_resid_se"]
    assert a["done_true"]["n_equals_remaining"]


def test_mean_se():
    from run_experiment import mean_se

    d = mean_se([1.0, 2.0, 3.0, 4.0])
    assert d["mean"] == 2.5 and d["n"] == 4
    assert d["se"] == pytest.approx(np.std([1, 2, 3, 4], ddof=1) / 2)


def test_sign_test_and_t_tail():
    assert sign_test_p(5, 5) == pytest.approx(1 / 32)
    assert sign_test_p(4, 5) == pytest.approx(6 / 32)
    assert t_tail_2sided(2.0, 4) == pytest.approx(0.1161, abs=1e-4)
    assert t_tail_2sided(1.96, 10_000) == pytest.approx(0.05, abs=1e-3)
