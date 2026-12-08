"""Ground-truth market simulator: discrete Almgren-Chriss dynamics (see CONTRACT.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketParams:
    X: float = 100_000.0  # shares to sell
    N: int = 20  # number of trading periods
    tau: float = 1.0  # length of one period
    S0: float = 100.0  # initial mid price
    sigma: float = 0.5  # price volatility per sqrt(unit time), $/share
    gamma: float = 2.5e-6  # permanent impact, $/share per (share/unit time)
    eta: float = 2e-5  # temporary impact, $/share per (share/unit time)
    lam: float = 1e-6  # risk aversion in mean + lam * var

    def __post_init__(self):
        assert self.eta_tilde > 0, "eta_tilde = eta - gamma*tau/2 must be positive"

    @property
    def eta_tilde(self) -> float:
        return self.eta - self.gamma * self.tau / 2.0

    @property
    def T(self) -> float:
        return self.N * self.tau


class TrueMarket:
    """S_k = S_{k-1} + sigma*sqrt(tau)*xi_k - tau*gamma*v_k,  fill_k = S_{k-1} - eta*v_k,  v_k = n_k/tau."""

    def __init__(self, params: MarketParams | None = None, seed: int = 0):
        self.params = params if params is not None else MarketParams()
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self) -> np.ndarray:
        p = self.params
        self.k = 0
        self.S = p.S0
        self.x = p.X
        self.last_return = 0.0
        self.proceeds = 0.0
        return self._obs()

    def _obs(self) -> np.ndarray:
        p = self.params
        return np.array([(p.N - self.k) / p.N, self.x / p.X, self.last_return], dtype=np.float64)

    def step(self, n_shares: float) -> tuple[np.ndarray, float, bool, dict]:
        p = self.params
        if self.k >= p.N:
            raise RuntimeError("episode is done; call reset()")
        self.k += 1
        done = self.k == p.N
        n = self.x if done else float(np.clip(n_shares, 0.0, self.x))
        v = n / p.tau
        S_prev = self.S
        fill_price = S_prev - p.eta * v
        dS = p.sigma * np.sqrt(p.tau) * self.rng.standard_normal() - p.tau * p.gamma * v
        self.S = S_prev + dS
        self.x -= n
        self.last_return = dS / S_prev
        self.proceeds += n * fill_price
        info = {"n_shares": n, "dS": dS, "S": self.S, "step": self.k}
        if done:
            info["cost"] = p.X * p.S0 - self.proceeds
        return self._obs(), fill_price, done, info
