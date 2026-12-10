"""Ground-truth market simulator: discrete Almgren-Chriss dynamics (see CONTRACT.md)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SQRT_C = 0.10 / np.sqrt(5000.0)  # sqrt-market temporary impact: c * sqrt(n) = $0.10/share at n = 5000 (TWAP pace)
SQRT_FILL_NOISE = 0.02  # sqrt-market fill noise sigma_f, $/share
IMPACTS = ("linear", "sqrt")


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


def _check_impact(impact: str, c: float, fill_noise: float, intraday: float = 0.0) -> None:
    if impact not in IMPACTS:
        raise ValueError(f"impact must be one of {IMPACTS}, got {impact!r}")
    if not c > 0 or not fill_noise >= 0:
        raise ValueError(f"need c > 0 and fill_noise >= 0, got c={c}, fill_noise={fill_noise}")
    if not -1 < intraday < np.inf:
        raise ValueError(f"need finite intraday > -1 (positive volume at the open and close), got {intraday}")


def volume_profile(N: int, intraday: float = 0.0) -> np.ndarray:
    """Intraday volume V_1..V_N, proportional to 1 + intraday * ((k - (N + 1) / 2) / ((N - 1) / 2))^2 (a U shape
    for intraday > 0), normalised to mean 1. intraday = 0 gives all ones."""
    if not -1 < intraday < np.inf:
        raise ValueError(f"need finite intraday > -1 (positive volume at the open and close), got {intraday}")
    k = np.arange(1, N + 1, dtype=np.float64)
    z = (k - (N + 1) / 2) / ((N - 1) / 2) if N > 1 else np.zeros(1)
    v = 1.0 + intraday * z**2
    return v / v.mean()


def fill_noise_rng(seed: int) -> np.random.Generator:
    """The fill-noise stream, independent of the price-shock stream `default_rng(seed)`."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))


class TrueMarket:
    """S_k = S_{k-1} + sigma*sqrt(tau)*xi_k - tau*gamma*v_k,  fill_k = S_{k-1} - eta*v_k,  v_k = n_k/tau.

    `impact="sqrt"` replaces the temporary impact with `c * sqrt(n_k)`; `fill_noise = sigma_f > 0` adds
    `sigma_f * eps_k` to every fill, `eps_k ~ N(0, 1)` from `fill_noise_rng(seed)` (one draw per step).
    `intraday = a != 0` makes the temporary impact a function of participation n_k / V_k, V = `volume_profile(N, a)`:
    `c * sqrt(n_k / V_k)` (sqrt) or `eta * v_k / V_k` (linear).
    """

    def __init__(
        self,
        params: MarketParams | None = None,
        seed: int = 0,
        impact: str = "linear",
        fill_noise: float = 0.0,
        c: float = SQRT_C,
        intraday: float = 0.0,
    ):
        _check_impact(impact, c, fill_noise, intraday)
        self.params = params if params is not None else MarketParams()
        self.seed = seed
        self.impact, self.fill_noise, self.c = impact, float(fill_noise), float(c)
        self.intraday = float(intraday)
        self.V = volume_profile(self.params.N, self.intraday) if self.intraday != 0.0 else None
        self.rng = np.random.default_rng(seed)
        self.fill_rng = fill_noise_rng(seed) if self.fill_noise > 0 else None
        self.reset()

    def reset(self, x_frac: float = 1.0, steps_left: int | None = None, last_return: float = 0.0) -> np.ndarray:
        """Start an episode holding `x_frac * X` shares with `steps_left` (default N) steps to go, at `S = S0`,
        with `last_return` as the obs' previous return."""
        p = self.params
        steps_left = p.N if steps_left is None else steps_left
        if not 0.0 <= x_frac <= 1.0:
            raise ValueError(f"x_frac must be in [0, 1], got {x_frac}")
        if steps_left != int(steps_left) or not 1 <= steps_left <= p.N:
            raise ValueError(f"steps_left must be an integer in [1, {p.N}], got {steps_left}")
        self.k = p.N - int(steps_left)
        self.S = p.S0
        self.x = x_frac * p.X
        self.x_start = self.x
        self.last_return = float(last_return)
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
        if self.V is not None:
            Vk = self.V[self.k - 1]
            fill_price = S_prev - (p.eta * v / Vk if self.impact == "linear" else self.c * np.sqrt(n / Vk))
        elif self.impact == "linear":
            fill_price = S_prev - p.eta * v
        else:
            fill_price = S_prev - self.c * np.sqrt(n)
        if self.fill_rng is not None:
            fill_price += self.fill_noise * self.fill_rng.standard_normal()
        dS = p.sigma * np.sqrt(p.tau) * self.rng.standard_normal() - p.tau * p.gamma * v
        self.S = S_prev + dS
        self.x -= n
        self.last_return = dS / S_prev
        self.proceeds += n * fill_price
        info = {"n_shares": n, "dS": dS, "S": self.S, "step": self.k}
        if done:
            info["cost"] = self.x_start * p.S0 - self.proceeds
        return self._obs(), fill_price, done, info

    def batch(self, n_copies: int, n_rollouts: int) -> BatchTrueMarket:
        """`n_copies` fresh copies of this market (as constructed), each running `n_rollouts` episodes, stepped together."""
        return BatchTrueMarket(
            self.params, self.seed, n_rollouts, n_copies, self.impact, self.fill_noise, self.c, self.intraday
        )


class BatchTrueMarket:
    """Vectorised TrueMarket: `n_copies` fresh `TrueMarket(params, seed)`s, each running `n_rollouts` consecutive
    episodes, advanced together. Row `b` is episode `b % n_rollouts` of copy `b // n_rollouts` and sees exactly the
    shocks of that episode of the unbatched market (common random numbers across copies).

    `reset()` returns obs of shape `(B, 3)`; `step(n_shares (B,))` returns `(obs (B, 3), fill (B,), done, info)` with
    `info` arrays of shape `(B,)` (and `cost` when done).
    """

    def __init__(
        self,
        params: MarketParams | None = None,
        seed: int = 0,
        n_rollouts: int = 1,
        n_copies: int = 1,
        impact: str = "linear",
        fill_noise: float = 0.0,
        c: float = SQRT_C,
        intraday: float = 0.0,
    ):
        _check_impact(impact, c, fill_noise, intraday)
        self.params = params if params is not None else MarketParams()
        self.seed = seed
        self.impact, self.fill_noise, self.c = impact, float(fill_noise), float(c)
        self.intraday = float(intraday)
        self.V = volume_profile(self.params.N, self.intraday) if self.intraday != 0.0 else None
        self.n_rollouts, self.n_copies = n_rollouts, n_copies
        self.B = n_rollouts * n_copies
        # One TrueMarket draws N shocks per episode in order, so episode e uses draws e*N .. e*N + N - 1.
        self.xi = np.tile(np.random.default_rng(seed).standard_normal((n_rollouts, self.params.N)), (n_copies, 1))
        self.eps = None
        if self.fill_noise > 0:
            self.eps = np.tile(fill_noise_rng(seed).standard_normal((n_rollouts, self.params.N)), (n_copies, 1))
        self.reset()

    def reset(self) -> np.ndarray:
        p = self.params
        self.k = 0
        self.S = np.full(self.B, p.S0)
        self.x = np.full(self.B, p.X)
        self.last_return = np.zeros(self.B)
        self.proceeds = np.zeros(self.B)
        return self._obs()

    def _obs(self) -> np.ndarray:
        p = self.params
        return np.column_stack([np.full(self.B, (p.N - self.k) / p.N), self.x / p.X, self.last_return])

    def step(self, n_shares: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        p = self.params
        if self.k >= p.N:
            raise RuntimeError("episode is done; call reset()")
        self.k += 1
        done = self.k == p.N
        n = self.x.copy() if done else np.clip(np.asarray(n_shares, dtype=np.float64), 0.0, self.x)
        v = n / p.tau
        S_prev = self.S
        if self.V is not None:
            Vk = self.V[self.k - 1]
            fill_price = S_prev - (p.eta * v / Vk if self.impact == "linear" else self.c * np.sqrt(n / Vk))
        elif self.impact == "linear":
            fill_price = S_prev - p.eta * v
        else:
            fill_price = S_prev - self.c * np.sqrt(n)
        if self.eps is not None:
            fill_price = fill_price + self.fill_noise * self.eps[:, self.k - 1]
        dS = p.sigma * np.sqrt(p.tau) * self.xi[:, self.k - 1] - p.tau * p.gamma * v
        self.S = S_prev + dS
        self.x = self.x - n
        self.last_return = dS / S_prev
        self.proceeds = self.proceeds + n * fill_price
        info = {"n_shares": n, "dS": dS, "S": self.S, "step": self.k}
        if done:
            info["cost"] = p.X * p.S0 - self.proceeds
        return self._obs(), fill_price, done, info


def sqrt_market(params: MarketParams | None = None, seed: int = 0, intraday: float = 0.0) -> TrueMarket:
    """The square-root market: `TrueMarket(params, seed, impact="sqrt", fill_noise=SQRT_FILL_NOISE, c=SQRT_C, intraday)`."""
    return TrueMarket(params, seed, impact="sqrt", fill_noise=SQRT_FILL_NOISE, c=SQRT_C, intraday=intraday)
