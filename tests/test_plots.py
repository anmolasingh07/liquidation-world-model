import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure

import ac
from evaluate import StaticSchedule, episode_costs
from market import MarketParams, TrueMarket
from plots import impact_curves, plot_cost_distributions, plot_holdings, plot_impact_curve

P = MarketParams()


class LinearWorldModel:
    """Synthetic world model: AC impact with scale factors, mean prediction at temperature 0."""

    def __init__(self, params, eta_scale=1.0, gamma_scale=1.0, seed=0):
        self.p, self.es, self.gs = params, eta_scale, gamma_scale
        self.rng = np.random.default_rng(seed)

    def sample(self, obs, n_shares, temperature, S_prev):
        p = self.p
        v = n_shares / p.tau
        noise = temperature * p.sigma * np.sqrt(p.tau) * self.rng.standard_normal()
        return noise - p.tau * self.gs * p.gamma * v, S_prev - self.es * p.eta * v


class SellFraction:
    def act(self, obs):
        return 0.25 * obs[1] * P.X


def test_impact_curves_exact_model_matches_truth():
    c = impact_curves(LinearWorldModel(P), P)
    assert c["n_shares"][0] == 0.0
    assert c["n_shares"][-1] == pytest.approx(0.5 * P.X)
    np.testing.assert_allclose(c["temporary_learned"], c["temporary_true"], atol=1e-12)
    np.testing.assert_allclose(c["permanent_learned"], c["permanent_true"], atol=1e-12)


def test_impact_curves_biased_model():
    c = impact_curves(LinearWorldModel(P, eta_scale=1.5, gamma_scale=0.5), P, n_points=11)
    assert len(c["n_shares"]) == 11
    np.testing.assert_allclose(c["temporary_learned"][1:] / c["temporary_true"][1:], 1.5)
    np.testing.assert_allclose(c["permanent_learned"][1:] / c["permanent_true"][1:], 0.5)


def test_plot_impact_curve(tmp_path):
    out = tmp_path / "impact.png"
    fig = plot_impact_curve(LinearWorldModel(P, eta_scale=1.2), P, path=out)
    assert isinstance(fig, Figure)
    assert out.stat().st_size > 0
    axes = fig.get_axes()
    assert len(axes) == 2
    x = axes[0].get_lines()[0].get_xdata()
    assert x[0] == 0.0 and x[-1] == pytest.approx(50.0)


def test_plot_holdings_arrays_and_policies(tmp_path):
    out = tmp_path / "holdings.png"
    fig = plot_holdings(
        {"twap": ac.twap_holdings(P), "ac policy": StaticSchedule(P, ac.optimal_holdings(P)), "frac": SellFraction()},
        P,
        path=out,
    )
    assert out.stat().st_size > 0
    lines = fig.get_axes()[0].get_lines()
    assert [l.get_label() for l in lines] == ["twap", "ac policy", "frac", "AC optimum"]
    np.testing.assert_allclose(lines[-1].get_ydata(), ac.optimal_holdings(P) / P.X)
    np.testing.assert_allclose(lines[1].get_ydata(), lines[-1].get_ydata(), atol=1e-9)
    assert lines[2].get_ydata()[-1] == 0.0


def test_plot_cost_distributions(tmp_path):
    out = tmp_path / "costs.png"
    f = lambda: TrueMarket(P, seed=0)
    costs = {
        "twap": episode_costs(StaticSchedule(P, ac.twap_holdings(P)), f, 300),
        "ac": episode_costs(StaticSchedule(P, ac.optimal_holdings(P)), f, 300),
    }
    fig = plot_cost_distributions(costs, bins=30, path=out)
    assert out.stat().st_size > 0
    ax = fig.get_axes()[0]
    assert len(ax.patches) == 60
    assert len(ax.get_lines()) == 2


def test_impact_curves_rejects_infeasible_obs():
    wm = LinearWorldModel(P)
    with pytest.raises(ValueError):
        impact_curves(wm, P, obs=np.array([0.5, 0.3, 0.0]))
    with pytest.raises(ValueError):
        impact_curves(wm, P, obs=np.array([1.0 / P.N, 1.0, 0.0]))
    c = impact_curves(wm, P, obs=np.array([0.5, 0.6, 0.0]))
    np.testing.assert_allclose(c["temporary_learned"], c["temporary_true"], atol=1e-12)


def test_plot_impact_curve_with_real_world_models(tmp_path):
    from tests.test_world_model import make_buffer
    from world_model import Ensemble, WorldModel

    buf = make_buffer(P, 300, seed=1)
    for wm in (WorldModel(P, seed=0, epochs=2).fit(buf), Ensemble(K=2, params=P, seed=0, epochs=2).fit(buf)):
        c = impact_curves(wm, P, n_points=6)
        for k in ("temporary_learned", "permanent_learned"):
            assert np.all(np.isfinite(c[k])) and c[k][0] == 0.0
        plot_impact_curve(wm, P, n_points=6, path=tmp_path / "wm.png")
