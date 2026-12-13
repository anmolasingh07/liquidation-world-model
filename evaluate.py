"""Policy evaluation on Markets with common random numbers, benchmarks and gap decomposition (see CONTRACT.md)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, Protocol

import numpy as np
import pandas as pd
import torch

from scipy.optimize import curve_fit

import ac
import ac_sqrt
from market import SQRT_C, MarketParams, TrueMarket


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


def _fill_frame(buffer: pd.DataFrame, p: MarketParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(n_shares, dS, S_{k-1} - fill_price) per buffer row. S_{k-1} is rebuilt per episode as p.S0 plus the earlier
    dS (in TrueMarket's summation order, so exactly), so each episode must hold contiguous steps starting at S0: a
    full-day episode from step 1 or a mid-day TrueMarket.reset start from step N - steps_left + 1."""
    need = {"episode_id", "step", "n_shares", "dS", "fill_price"}
    if missing := need - set(buffer.columns):
        raise ValueError(f"buffer is missing columns {sorted(missing)}")
    df = buffer.sort_values(["episode_id", "step"], kind="stable")
    if len(df) < 3:
        raise ValueError("buffer needs at least 3 rows")
    ep = df["episode_id"]
    step = df["step"].to_numpy()
    first = df.groupby("episode_id", sort=False)["step"].transform("first").to_numpy()
    if not np.array_equal(step - first, df.groupby("episode_id", sort=False).cumcount().to_numpy()) or np.any(first < 1):
        raise ValueError("every episode must contain contiguous steps")
    S_prev = df["dS"].groupby(ep).shift(1, fill_value=p.S0).groupby(ep).cumsum().to_numpy()
    n = df["n_shares"].to_numpy(dtype=np.float64)
    return n, df["dS"].to_numpy(dtype=np.float64), S_prev - df["fill_price"].to_numpy(dtype=np.float64)


def _permanent(n: np.ndarray, dS: np.ndarray, p: MarketParams) -> tuple[dict, dict]:
    """dS = -gamma * n + sigma * sqrt(tau) * xi by OLS: estimates and SEs of gamma and sigma."""
    neg_gamma, gamma_se, s2 = _ols_through_origin(n, dS)
    sigma = float(np.sqrt(s2 / p.tau))
    return {"gamma": -neg_gamma, "sigma": sigma}, {"gamma": gamma_se, "sigma": sigma / np.sqrt(2.0 * (len(n) - 1))}


def _plug_params(p: MarketParams, est: dict) -> MarketParams:
    try:
        return replace(p, **est)
    except AssertionError:
        raise ValueError(f"estimates give eta_tilde = eta - gamma * tau / 2 <= 0: {est}") from None


def plugin_ac(buffer: pd.DataFrame, params: MarketParams | None = None) -> dict:
    """Plug-in Almgren-Chriss: estimate gamma, sigma and eta from buffer rows by OLS, then solve ac.py.

    S_{k-1} is rebuilt per episode as params.S0 plus the earlier dS, so episodes must hold contiguous steps from S0.
    - permanent: dS = -gamma * n + sigma * sqrt(tau) * xi        (gamma: slope; sigma: residual sd / sqrt(tau))
    - temporary: S_{k-1} - fill = eta * (n / tau) + e            (eta: slope)
    Standard errors are the OLS slope SEs; se(sigma) = sigma / sqrt(2 * (m - 1)).
    X, N, tau, S0 and lam come from params. Returns {"holdings", "params" (the plug-in MarketParams),
    "estimates": {"gamma", "sigma", "eta"}, "se": {"gamma", "sigma", "eta"}, "n_rows"}.
    """
    p = params if params is not None else MarketParams()
    n, dS, impact = _fill_frame(buffer, p)
    est, se = _permanent(n, dS, p)
    eta, eta_se, _ = _ols_through_origin(n / p.tau, impact)
    est["eta"], se["eta"] = eta, eta_se
    plug = _plug_params(p, est)
    return {"holdings": ac.optimal_holdings(plug), "params": plug, "estimates": est, "se": se, "n_rows": len(n)}


def plugin_linear_sqrt(buffer: pd.DataFrame, params: MarketParams | None = None) -> dict:
    """Misspecified plug-in for the sqrt market: fit a linear eta to the fills and solve ac.py (`plugin_ac`)."""
    return plugin_ac(buffer, params)


def _power_law(n: np.ndarray, a: float, p: float, n0: float) -> np.ndarray:
    return a * (n / n0) ** p


def plugin_power(buffer: pd.DataFrame, params: MarketParams | None = None) -> dict:
    """Plug-in power-law impact: fit S_{k-1} - fill = c * n^p + sigma_f * eps by nonlinear least squares, then solve
    ac_sqrt.py with exponent p.

    gamma and sigma come from the same OLS as `plugin_ac`. The NLS uses rows with n > 0 (n = 0 rows carry no
    information on c or p) and is solved as a * (n / n0)^p with n0 the median trade, c = a * n0^-p. SEs of (a, p)
    come from scipy curve_fit's covariance, se(c) by the delta method. fill_noise = residual sd (ddof = 2) of the fit
    rows, se = fill_noise / sqrt(2 * (m - 2)). Returns {"holdings", "params" (MarketParams with gamma, sigma),
    "estimates": {"gamma", "sigma", "c", "p", "fill_noise"}, "se": (same keys), "cov_cp" (2x2), "n_rows", "n_fit"}.
    """
    p_ = params if params is not None else MarketParams()
    n, dS, impact = _fill_frame(buffer, p_)
    est, se = _permanent(n, dS, p_)
    m = n > 0
    if m.sum() < 3:
        raise ValueError("plugin_power needs at least 3 rows with n_shares > 0")
    nf, yf = n[m], impact[m]
    n0 = float(np.median(nf))
    if nf.max() - nf.min() <= 1e-9 * nf.max():
        raise ValueError("plugin_power needs varying n_shares to identify the exponent p")
    pos = yf > 0
    if pos.sum() >= 2:  # start from the log-log OLS fit
        p0, la = np.polyfit(np.log(nf[pos] / n0), np.log(yf[pos]), 1)
        start = (float(np.exp(la)), float(p0))
    else:
        start = (float(np.mean(np.abs(yf))) or 1.0, 1.0)

    def jac(x, a, p):
        r = (x / n0) ** p
        return np.column_stack([r, a * r * np.log(x / n0)])

    (a, pw), cov_ap = curve_fit(lambda x, a, p: _power_law(x, a, p, n0), nf, yf, p0=start, jac=jac, method="lm", maxfev=10_000)
    c = float(a * n0**-pw)
    g = np.array([[n0**-pw, -c * np.log(n0)], [0.0, 1.0]])  # d(c, p) / d(a, p)
    cov_cp = g @ cov_ap @ g.T
    resid = yf - _power_law(nf, a, pw, n0)
    sf = float(np.sqrt(resid @ resid / (len(nf) - 2)))
    est |= {"c": c, "p": float(pw), "fill_noise": sf}
    se |= {"c": float(np.sqrt(cov_cp[0, 0])), "p": float(np.sqrt(cov_cp[1, 1])), "fill_noise": sf / np.sqrt(2.0 * (len(nf) - 2))}
    plug = _plug_params(p_, {"gamma": est["gamma"], "sigma": est["sigma"]})
    opt = ac_sqrt.optimise(plug, c=c, fill_noise=sf, power=float(pw))
    if not opt["success"]:
        raise ValueError(f"ac_sqrt.optimise failed on the plug-in estimates {est}: {opt['message']}")
    return {"holdings": opt["holdings"], "params": plug, "estimates": est, "se": se, "cov_cp": cov_cp,
            "n_rows": len(n), "n_fit": int(m.sum())}


def true_objective(
    params: MarketParams,
    holdings: np.ndarray,
    impact: str = "linear",
    fill_noise: float = 0.0,
    c: float = SQRT_C,
    intraday: float = 0.0,
) -> float:
    """Exact objective of a static schedule in TrueMarket(params, impact=impact, fill_noise=fill_noise, c=c,
    intraday=intraday): ac.objective for the default linear market, else ac_sqrt.objective (linear impact as power 1,
    c = eta / tau)."""
    if impact == "linear":
        if fill_noise == 0.0 and intraday == 0.0:
            return ac.objective(params, holdings)
        return ac_sqrt.objective(
            params, holdings, c=params.eta / params.tau, fill_noise=fill_noise, power=1.0, intraday=intraday
        )
    return ac_sqrt.objective(params, holdings, c=c, fill_noise=fill_noise, intraday=intraday)


def benchmarks(
    params: MarketParams | None = None,
    seed: int = 0,
    n_paths: int = 10_000,
    buffer: pd.DataFrame | None = None,
    impact: str = "linear",
    fill_noise: float = 0.0,
    c: float = SQRT_C,
    intraday: float = 0.0,
) -> dict[str, dict]:
    """TWAP, AC optimum, (sqrt market) the ac_sqrt numerical optimum and (given a buffer) the plug-ins plugin_ac,
    plugin_linear_sqrt and plugin_power, evaluated on TrueMarket(params, seed, impact, fill_noise, c) with common
    random numbers. `intraday` sets the true market's volume profile; the plug-ins fit constant parameters, so they
    ignore it.

    Every entry carries "analytic", the exact true-market objective of its schedule (`true_objective`). Plug-in
    entries also carry their "estimates" and "se".
    """
    p = params if params is not None else MarketParams()
    policies = benchmark_policies(p)
    if impact == "sqrt":
        policies["ac_sqrt"] = StaticSchedule(p, ac_sqrt.optimal_holdings(p, c=c, fill_noise=fill_noise, intraday=intraday))
    plugs = {}
    if buffer is not None:
        plugs = {"plugin_ac": plugin_ac(buffer, p), "plugin_linear_sqrt": plugin_linear_sqrt(buffer, p),
                 "plugin_power": plugin_power(buffer, p)}
        policies |= {name: StaticSchedule(p, plug["holdings"]) for name, plug in plugs.items()}
    res = compare(policies, lambda: TrueMarket(p, seed=seed, impact=impact, fill_noise=fill_noise, c=c, intraday=intraday), n_paths)
    for name, pol in policies.items():
        res[name]["analytic"] = true_objective(p, pol.holdings, impact, fill_noise, c, intraday)
    for name, plug in plugs.items():
        res[name] |= {"estimates": plug["estimates"], "se": plug["se"]}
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
