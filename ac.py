"""Almgren-Chriss closed-form optimal schedule and analytic moments of static schedules."""

from __future__ import annotations

import numpy as np

from market import MarketParams


def eta_tilde(params: MarketParams) -> float:
    return params.eta_tilde


def kappa(params: MarketParams) -> float:
    """Solve (2/tau^2)(cosh(kappa tau) - 1) = lam sigma^2 / eta_tilde for kappa."""
    p = params
    et = eta_tilde(p)
    return float(np.arccosh(1.0 + p.lam * p.sigma**2 * p.tau**2 / (2.0 * et)) / p.tau)


def twap_holdings(params: MarketParams) -> np.ndarray:
    p = params
    return p.X * (1.0 - np.arange(p.N + 1) / p.N)


def optimal_holdings(params: MarketParams) -> np.ndarray:
    """Holdings x_0..x_N (x_0 = X, x_N = 0): x_j = X sinh(kappa(T - t_j)) / sinh(kappa T)."""
    p = params
    k = kappa(p)
    if k * p.T < 1e-8:
        return twap_holdings(p)
    t = np.arange(p.N + 1) * p.tau
    # sinh(k(T-t))/sinh(kT) rewritten with decaying exponentials so large kappa*T cannot overflow.
    x = p.X * np.exp(-k * t) * -np.expm1(-2.0 * k * (p.T - t)) / -np.expm1(-2.0 * k * p.T)
    x[-1] = 0.0
    return x


def trades(holdings: np.ndarray) -> np.ndarray:
    """Shares sold in each period, n_k = x_{k-1} - x_k."""
    return -np.diff(np.asarray(holdings, dtype=np.float64))


def _check(params: MarketParams, holdings: np.ndarray) -> np.ndarray:
    x = np.asarray(holdings, dtype=np.float64)
    if x.shape != (params.N + 1,) or not np.all(np.isfinite(x)) or not np.isclose(x[0], params.X) or not np.isclose(x[-1], 0.0):
        raise ValueError("holdings must be finite with length N+1, x_0 = X and x_N = 0")
    if np.any(np.diff(x) > 0):
        raise ValueError("holdings must be non-increasing (TrueMarket only sells)")
    return x


def expected_cost(params: MarketParams, holdings: np.ndarray) -> float:
    """E[IS] = gamma * sum_k n_k x_k + (eta/tau) * sum_k n_k^2  (= gamma X^2/2 + (eta_tilde/tau) sum n_k^2)."""
    x = _check(params, holdings)
    n = trades(x)
    return float(params.gamma * np.sum(n * x[1:]) + params.eta / params.tau * np.sum(n**2))


def cost_variance(params: MarketParams, holdings: np.ndarray) -> float:
    """Var[IS] = sigma^2 * tau * sum_{k=1}^{N} x_k^2."""
    x = _check(params, holdings)
    return float(params.sigma**2 * params.tau * np.sum(x[1:] ** 2))


def objective(params: MarketParams, holdings: np.ndarray) -> float:
    return expected_cost(params, holdings) + params.lam * cost_variance(params, holdings)
