"""Policy evaluation on Markets with common random numbers, benchmarks and gap decomposition (see CONTRACT.md)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

import ac
from market import MarketParams, TrueMarket


class Policy(Protocol):
    def act(self, obs: np.ndarray) -> float: ...


class StaticSchedule:
    """Policy that follows a static holdings schedule x_0..x_N, whatever the price path."""

    def __init__(self, params: MarketParams, holdings: np.ndarray):
        self.params = params
        self.holdings = ac._check(params, holdings)

    def act(self, obs: np.ndarray) -> float:
        p = self.params
        k = p.N - int(round(obs[0] * p.N))
        target = self.holdings[min(k + 1, p.N)]
        return max(obs[1] * p.X - target, 0.0)


@torch.inference_mode()
def rollout(policy: Policy, market) -> tuple[np.ndarray, float]:
    """Run one episode; returns realised holdings x_0..x_N and the episode cost."""
    obs = market.reset()
    x = [market.params.X]
    done = False
    while not done:
        obs, _, done, info = market.step(policy.act(obs))
        x.append(x[-1] - info["n_shares"])
    return np.asarray(x, dtype=np.float64), float(info["cost"])


def episode_costs(policy: Policy, market_factory: Callable[[], Any], n_paths: int) -> np.ndarray:
    """Costs of n_paths episodes on one market from market_factory().

    Every TrueMarket episode draws exactly N shocks, so path i sees the same shocks
    for every policy: calling this with the same factory gives common random numbers.
    """
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    market = market_factory()
    return np.array([rollout(policy, market)[1] for _ in range(n_paths)])


@torch.inference_mode()
def batch_rollout(policy, market) -> tuple[np.ndarray, np.ndarray]:
    """One batched episode on a batch market (`BatchTrueMarket` / `BatchDreamMarket`) with a batched policy
    (`act(obs (B, 3)) -> (B,)`, e.g. `ControllerBatch`). Returns holdings `(B, N + 1)` and costs `(B,)`."""
    obs = market.reset()
    x = [np.full(len(obs), float(market.params.X))]
    done = False
    while not done:
        obs, _, done, info = market.step(policy.act(obs))
        x.append(x[-1] - info["n_shares"])
    return np.stack(x, axis=1), np.asarray(info["cost"], dtype=np.float64)


def batch_evaluate(policy, market) -> dict:
    """`evaluate` on a batch market: summary of the costs of all of its rows."""
    return summarise(batch_rollout(policy, market)[1], market.params.lam)


def summarise(costs: np.ndarray, lam: float) -> dict:
    mean = float(np.mean(costs))
    var = float(np.var(costs, ddof=1))
    return {"mean": mean, "var": var, "objective": mean + lam * var}


def evaluate(policy: Policy, market_factory: Callable[[], Any], n_paths: int) -> dict:
    """{"mean", "var" (ddof=1), "objective" = mean + lam * var} over n_paths episode costs."""
    if n_paths < 2:
        raise ValueError("n_paths must be >= 2 for a sample variance")
    market = market_factory()
    costs = episode_costs(policy, lambda: market, n_paths)
    return summarise(costs, market.params.lam)


def benchmark_policies(params: MarketParams) -> dict[str, StaticSchedule]:
    return {
        "twap": StaticSchedule(params, ac.twap_holdings(params)),
        "ac": StaticSchedule(params, ac.optimal_holdings(params)),
    }


def compare(
    policies: Mapping[str, Policy], market_factory: Callable[[], Any], n_paths: int
) -> dict[str, dict]:
    """evaluate() every policy on its own market_factory() market, so all share the same shocks."""
    return {name: evaluate(pol, market_factory, n_paths) for name, pol in policies.items()}


def _ols_through_origin(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Slope of y = b x + e, its standard error, and the residual variance (ddof = 1)."""
    xx = float(x @ x)
    b = float(x @ y) / xx
    r = y - b * x
    s2 = float(r @ r) / (len(x) - 1)
    return b, float(np.sqrt(s2 / xx)), s2


def plugin_ac(buffer: pd.DataFrame, params: MarketParams | None = None) -> dict:
    """Plug-in Almgren-Chriss: estimate gamma, sigma and eta from buffer rows by OLS, then solve ac.py.

    S_{k-1} is rebuilt per episode as params.S0 plus the earlier dS, so episodes must hold steps 1..k contiguously.
    - permanent: dS = -gamma * n + sigma * sqrt(tau) * xi        (gamma: slope; sigma: residual sd / sqrt(tau))
    - temporary: S_{k-1} - fill = eta * (n / tau) + e            (eta: slope)
    Standard errors are the OLS slope SEs; se(sigma) = sigma / sqrt(2 * (m - 1)).
    X, N, tau, S0 and lam come from params. Returns {"holdings", "params" (the plug-in MarketParams),
    "estimates": {"gamma", "sigma", "eta"}, "se": {"gamma", "sigma", "eta"}, "n_rows"}.
    """
    p = params if params is not None else MarketParams()
    need = {"episode_id", "step", "n_shares", "dS", "fill_price"}
    if missing := need - set(buffer.columns):
        raise ValueError(f"buffer is missing columns {sorted(missing)}")
    df = buffer.sort_values(["episode_id", "step"], kind="stable")
    if len(df) < 3:
        raise ValueError("buffer needs at least 3 rows")
    g = df.groupby("episode_id", sort=False)
    if not np.array_equal(df["step"].to_numpy(), g.cumcount().to_numpy() + 1):
        raise ValueError("every episode must contain steps 1..k contiguously")
    # Same additions in the same order as TrueMarket (S += dS), so S_{k-1} is rebuilt exactly.
    S_prev = df["dS"].groupby(df["episode_id"]).shift(1, fill_value=p.S0).groupby(df["episode_id"]).cumsum().to_numpy()
    n = df["n_shares"].to_numpy(dtype=np.float64)
    neg_gamma, gamma_se, s2 = _ols_through_origin(n, df["dS"].to_numpy(dtype=np.float64))
    eta, eta_se, _ = _ols_through_origin(n / p.tau, S_prev - df["fill_price"].to_numpy(dtype=np.float64))
    sigma = float(np.sqrt(s2 / p.tau))
    est = {"gamma": -neg_gamma, "sigma": sigma, "eta": eta}
    try:
        plug = replace(p, **est)
    except AssertionError:
        raise ValueError(f"estimates give eta_tilde = eta - gamma * tau / 2 <= 0: {est}") from None
    return {
        "holdings": ac.optimal_holdings(plug),
        "params": plug,
        "estimates": est,
        "se": {"gamma": gamma_se, "sigma": sigma / np.sqrt(2.0 * (len(n) - 1)), "eta": eta_se},
        "n_rows": len(n),
    }


def benchmarks(
    params: MarketParams | None = None,
    seed: int = 0,
    n_paths: int = 10_000,
    buffer: pd.DataFrame | None = None,
) -> dict[str, dict]:
    """TWAP, AC optimum and (given a buffer) plug-in AC, evaluated on TrueMarket(params, seed) with common random numbers.

    Every entry carries "analytic", the true-parameter ac.objective of its schedule. "plugin_ac" also carries
    the plugin_ac "estimates" and "se".
    """
    p = params if params is not None else MarketParams()
    policies = benchmark_policies(p)
    plug = None
    if buffer is not None:
        plug = plugin_ac(buffer, p)
        policies["plugin_ac"] = StaticSchedule(p, plug["holdings"])
    res = compare(policies, lambda: TrueMarket(p, seed=seed), n_paths)
    res["twap"]["analytic"] = ac.objective(p, ac.twap_holdings(p))
    res["ac"]["analytic"] = ac.objective(p, ac.optimal_holdings(p))
    if plug is not None:
        res["plugin_ac"] |= {"analytic": ac.objective(p, plug["holdings"]), "estimates": plug["estimates"], "se": plug["se"]}
    return res


def _value(c: float | Mapping) -> float:
    return float(c["objective"] if isinstance(c, Mapping) else c)


def decompose(c_dream: float | Mapping, c_real: float | Mapping, optimum: float | Mapping) -> dict:
    """Split the gap to the optimum into world-model and optimiser terms: total = world_model + optimiser.

    Each argument may be a float or an evaluate() dict (its "objective" is used).
    - total       = c_dream - optimum
    - world_model = c_dream - c_real
    - optimiser   = c_real  - optimum
    """
    d, r, o = _value(c_dream), _value(c_real), _value(optimum)
    return {"total": d - o, "world_model": d - r, "optimiser": r - o}
