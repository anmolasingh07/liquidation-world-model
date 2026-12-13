"""Static schedules in the square-root market: exact moments of IS and the numerically optimal schedule.

Market (`TrueMarket(impact="sqrt", fill_noise=sigma_f)`): fill_k = S_{k-1} - c * n_k^power + sigma_f * eps_k,
S_k = S_{k-1} + sigma * sqrt(tau) * xi_k - gamma * n_k, with power = 1/2. For a static schedule
IS = sum_k (gamma n_k - sigma sqrt(tau) xi_k) x_k + c sum_k n_k^(1+power) - sigma_f sum_k n_k eps_k, so
E[IS] = gamma sum_k n_k x_k + c sum_k n_k^(1+power) and Var[IS] = sigma^2 tau sum_k x_k^2 + sigma_f^2 sum_k n_k^2.
With an intraday volume profile V = `market.volume_profile(N, intraday)` the temporary impact is c * (n_k / V_k)^power,
so the impact term becomes c sum_k V_k^-power n_k^(1+power); Var is unchanged.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

import ac
from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, volume_profile

POWER = 0.5


def _impact_weights(params: MarketParams, power: float, intraday: float) -> np.ndarray | float:
    return volume_profile(params.N, intraday) ** -power if intraday != 0.0 else 1.0


def expected_cost(
    params: MarketParams, holdings: np.ndarray, c: float = SQRT_C, power: float = POWER, intraday: float = 0.0
) -> float:
    """E[IS] = gamma * sum_k n_k x_k + c * sum_k V_k^-power n_k^(1 + power), V = volume_profile(N, intraday)."""
    x = ac._check(params, holdings)
    n = ac.trades(x)
    w = _impact_weights(params, power, intraday)
    return float(params.gamma * np.sum(n * x[1:]) + c * np.sum(w * n ** (1.0 + power)))


def cost_variance(params: MarketParams, holdings: np.ndarray, fill_noise: float = SQRT_FILL_NOISE) -> float:
    """Var[IS] = sigma^2 * tau * sum_{k=1..N} x_k^2 + fill_noise^2 * sum_k n_k^2."""
    x = ac._check(params, holdings)
    n = ac.trades(x)
    return float(params.sigma**2 * params.tau * np.sum(x[1:] ** 2) + fill_noise**2 * np.sum(n**2))


def objective(
    params: MarketParams,
    holdings: np.ndarray,
    c: float = SQRT_C,
    fill_noise: float = SQRT_FILL_NOISE,
    power: float = POWER,
    intraday: float = 0.0,
) -> float:
    """E[IS] + lam * Var[IS]."""
    return expected_cost(params, holdings, c, power, intraday) + params.lam * cost_variance(params, holdings, fill_noise)


def optimise(
    params: MarketParams,
    c: float = SQRT_C,
    fill_noise: float = SQRT_FILL_NOISE,
    power: float = POWER,
    x0: np.ndarray | None = None,
    intraday: float = 0.0,
) -> dict:
    """Minimise `objective` over static schedules with scipy SLSQP (analytic gradient) on the trade fractions
    u = n / X, with 0 <= u_k <= 1 and sum_k u_k = 1. Multi-start (the objective is nonconvex for power < 1): from `x0`
    (holdings; default `ac.optimal_holdings(params)`), TWAP, geometric schedules u_k ~ r^k (r = 0.8, 0.5) and the
    immediate sale and the cheapest single-period sale; returns the best successful run. Deterministic. Returns {"holdings", "objective", "success", "nit", "message"}."""
    p = params
    X, lam = p.X, p.lam
    start = ac.trades(ac.optimal_holdings(p) if x0 is None else ac._check(p, x0)) / X
    scale = max(objective(p, ac.twap_holdings(p), c, fill_noise, power, intraday), 1.0)
    w = _impact_weights(p, power, intraday)
    a_perm, a_tmp = p.gamma * X**2, c * X ** (1.0 + power)
    a_var, a_fill = lam * p.sigma**2 * p.tau * X**2, lam * fill_noise**2 * X**2

    def f(u):
        u = np.maximum(u, 0.0)
        y = 1.0 - np.cumsum(u)  # x_k / X, k = 1..N
        tail_u = np.cumsum(u[::-1])[::-1]  # sum_{k >= j} u_k
        tail_y = np.cumsum(y[::-1])[::-1]  # sum_{k >= j} y_k
        val = a_perm * u @ y + a_tmp * np.sum(w * u ** (1.0 + power)) + a_var * y @ y + a_fill * u @ u
        grad = a_perm * (y - tail_u) + a_tmp * (1.0 + power) * w * u**power - 2.0 * a_var * tail_y + 2.0 * a_fill * u
        return val / scale, grad / scale

    def solve(u0):
        return minimize(
            f, u0, jac=True, method="SLSQP", bounds=[(0.0, 1.0)] * p.N,
            constraints=[{"type": "eq", "fun": lambda u: np.sum(u) - 1.0, "jac": lambda u: np.ones_like(u)}],
            options={"ftol": 1e-15, "maxiter": 1000},
        )

    # The objective is nonconvex for power < 1, so SLSQP can stall at a stationary point such as TWAP: multi-start
    # from the given start, TWAP, geometric front-loaded schedules, the immediate sale and the cheapest single-period
    # sale (not the first one when intraday < 0 puts the volume peak mid-day), keep the best.
    k = np.arange(p.N)
    e = np.eye(p.N)
    best_single = min(range(p.N), key=lambda j: f(e[j])[0])
    singles = [e[0]] + ([e[best_single]] if best_single else [])
    starts = [start, np.full(p.N, 1.0 / p.N)] + [r**k / np.sum(r**k) for r in (0.8, 0.5)] + singles
    runs = [solve(u0) for u0 in starts]
    ok = [r for r in runs if r.success] or runs
    res = min(ok, key=lambda r: r.fun)
    u = np.clip(res.x, 0.0, None)
    u /= u.sum()
    x = np.concatenate([[X], X * (1.0 - np.cumsum(u))])
    x[-1] = 0.0
    x = np.minimum.accumulate(np.maximum(x, 0.0))
    return {"holdings": x, "objective": objective(p, x, c, fill_noise, power, intraday), "success": bool(res.success),
            "nit": int(res.nit), "message": str(res.message)}


def optimal_holdings(
    params: MarketParams,
    c: float = SQRT_C,
    fill_noise: float = SQRT_FILL_NOISE,
    power: float = POWER,
    intraday: float = 0.0,
) -> np.ndarray:
    """Holdings x_0..x_N of the numerically optimal static schedule (`optimise`); raises RuntimeError on failure."""
    out = optimise(params, c, fill_noise, power, intraday=intraday)
    if not out["success"]:
        raise RuntimeError(f"ac_sqrt.optimise failed: {out['message']}")
    return out["holdings"]
