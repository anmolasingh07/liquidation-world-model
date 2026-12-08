"""Diagnostic plots: holdings vs AC, cost distributions, learned vs true impact (see CONTRACT.md)."""

from __future__ import annotations

import os
from collections.abc import Mapping

import numpy as np
from matplotlib.figure import Figure

import ac
from evaluate import rollout
from market import MarketParams, TrueMarket


def _save(fig: Figure, path: str | os.PathLike | None) -> Figure:
    if path is not None:
        fig.savefig(path, dpi=120, bbox_inches="tight")
    return fig


def plot_holdings(
    curves: Mapping[str, object],
    params: MarketParams | None = None,
    seed: int = 0,
    path: str | os.PathLike | None = None,
) -> Figure:
    """Holdings x_k / X against t_k, with the AC optimum overlaid.

    Values are holdings arrays of shape (N + 1,) or policies (objects with act); a policy
    is rolled out for one episode on TrueMarket(params, seed).
    """
    p = params if params is not None else MarketParams()
    t = np.arange(p.N + 1) * p.tau
    fig = Figure(figsize=(7, 4.5))
    ax = fig.add_subplot()
    for name, c in curves.items():
        x = rollout(c, TrueMarket(p, seed=seed))[0] if hasattr(c, "act") else np.asarray(c, dtype=np.float64)
        ax.plot(t, x / p.X, marker="o", ms=3, label=name)
    ax.plot(t, ac.optimal_holdings(p) / p.X, "k--", lw=2, label="AC optimum")
    ax.set_xlabel("time t")
    ax.set_ylabel("holdings x / X")
    ax.set_title("Holdings vs Almgren-Chriss optimum")
    ax.grid(alpha=0.3)
    ax.legend()
    return _save(fig, path)


def plot_cost_distributions(
    costs: Mapping[str, np.ndarray], bins: int = 60, path: str | os.PathLike | None = None
) -> Figure:
    """Overlaid histograms of per-path costs (e.g. evaluate.episode_costs) on shared bins."""
    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in costs.items()}
    edges = np.histogram_bin_edges(np.concatenate(list(arrays.values())), bins=bins)
    fig = Figure(figsize=(7, 4.5))
    ax = fig.add_subplot()
    for name, c in arrays.items():
        _, _, bars = ax.hist(c, bins=edges, alpha=0.45, label=f"{name} (mean {c.mean():,.0f}, sd {c.std(ddof=1):,.0f})")
        ax.axvline(c.mean(), color=bars[0].get_facecolor()[:3], ls="--")
    ax.set_xlabel("implementation shortfall ($)")
    ax.set_ylabel("paths")
    ax.set_title("Cost distributions")
    ax.legend()
    return _save(fig, path)


def impact_curves(
    world_model,
    params: MarketParams | None = None,
    obs: np.ndarray | None = None,
    max_frac: float = 0.5,
    n_points: int = 51,
    S_prev: float | None = None,
) -> dict[str, np.ndarray]:
    """Learned vs true impact for trade sizes 0..max_frac * X at obs (default: episode start).

    Learned impact uses world_model.sample(obs, n, 0.0, S_prev) (S_prev defaults to S0) relative
    to the zero-trade prediction: temporary = fill(0) - fill(n),
    permanent = dS(0) - dS(n). True: eta * n / tau and gamma * n.
    """
    p = params if params is not None else MarketParams()
    o = np.array([1.0, 1.0, 0.0]) if obs is None else np.asarray(obs, dtype=np.float64)
    if max_frac > o[1] + 1e-12 or o[0] * p.N < 1.5:
        raise ValueError("obs must hold >= max_frac * X shares and not be the final (forced-sale) step")
    n = np.linspace(0.0, max_frac * p.X, n_points)
    S = p.S0 if S_prev is None else float(S_prev)
    pred = np.array([world_model.sample(o, float(ni), 0.0, S) for ni in n])
    dS0, fill0 = world_model.sample(o, 0.0, 0.0, S)
    return {
        "n_shares": n,
        "temporary_learned": fill0 - pred[:, 1],
        "temporary_true": p.eta * n / p.tau,
        "permanent_learned": dS0 - pred[:, 0],
        "permanent_true": p.gamma * n,
    }


def plot_impact_curve(
    world_model,
    params: MarketParams | None = None,
    obs: np.ndarray | None = None,
    max_frac: float = 0.5,
    n_points: int = 51,
    S_prev: float | None = None,
    path: str | os.PathLike | None = None,
) -> Figure:
    """Learned vs true temporary (fill) and permanent (dS) impact over trade sizes 0..50% of X."""
    p = params if params is not None else MarketParams()
    c = impact_curves(world_model, p, obs, max_frac, n_points, S_prev)
    pct = 100.0 * c["n_shares"] / p.X
    fig = Figure(figsize=(10, 4))
    for ax, kind, title in zip(fig.subplots(1, 2), ("temporary", "permanent"), ("fill price impact", "price move impact")):
        ax.plot(pct, c[f"{kind}_true"], "k--", lw=2, label="true")
        ax.plot(pct, c[f"{kind}_learned"], label="learned")
        ax.set_xlabel("trade size (% of X)")
        ax.set_ylabel("$/share")
        ax.set_title(f"{kind.capitalize()} impact ({title})")
        ax.grid(alpha=0.3)
        ax.legend()
    return _save(fig, path)
