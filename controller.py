"""Tiny MLP controller: [t_left_frac, x_left_frac] -> fraction of remaining shares to sell (see CONTRACT.md)."""

from __future__ import annotations

import numpy as np

from market import MarketParams

HIDDEN = 20
N_INPUTS = 2


class Controller:
    """2 -> HIDDEN (tanh) -> 1 (sigmoid) MLP. Output is the fraction of shares still held to sell this step."""

    n_params = N_INPUTS * HIDDEN + HIDDEN + HIDDEN + 1  # 81

    def __init__(self, W1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: float, X: float = MarketParams.X):
        self.W1 = W1
        self.b1 = b1
        self.w2 = w2
        self.b2 = float(b2)
        self.X = float(X)

    @classmethod
    def from_params(cls, theta: np.ndarray, X: float = MarketParams.X) -> Controller:
        theta = np.asarray(theta, dtype=np.float64)
        if theta.shape != (cls.n_params,):
            raise ValueError(f"theta must have shape ({cls.n_params},), got {theta.shape}")
        i = N_INPUTS * HIDDEN
        W1 = theta[:i].reshape(HIDDEN, N_INPUTS)
        b1 = theta[i : i + HIDDEN]
        w2 = theta[i + HIDDEN : i + 2 * HIDDEN]
        b2 = theta[-1]
        return cls(W1, b1, w2, b2, X=X)

    @property
    def theta(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1, self.w2, [self.b2]])

    def fraction(self, obs: np.ndarray) -> float:
        h = np.tanh(self.W1 @ np.asarray(obs[:N_INPUTS], dtype=np.float64) + self.b1)
        z = float(self.w2 @ h + self.b2)
        return float(0.5 * (1.0 + np.tanh(0.5 * z)))  # overflow-safe sigmoid

    def act(self, obs: np.ndarray) -> float:
        return self.fraction(obs) * obs[1] * self.X


class ControllerBatch:
    """C Controllers acting on one batch: row b uses controller b // n_rollouts (blocks of n_rollouts rows).

    `act(obs (C * n_rollouts, 3)) -> (C * n_rollouts,)` matches `Controller.act` row by row.
    """

    def __init__(self, thetas: np.ndarray, n_rollouts: int = 1, X: float = MarketParams.X):
        ctrls = [Controller.from_params(th, X=X) for th in np.atleast_2d(np.asarray(thetas, dtype=np.float64))]
        self.W1 = np.stack([c.W1 for c in ctrls])  # (C, HIDDEN, N_INPUTS)
        self.b1 = np.stack([c.b1 for c in ctrls])
        self.w2 = np.stack([c.w2 for c in ctrls])
        self.b2 = np.array([c.b2 for c in ctrls])
        self.n_rollouts = n_rollouts
        self.X = float(X)

    def fraction(self, obs: np.ndarray) -> np.ndarray:
        o = np.asarray(obs[:, :N_INPUTS], dtype=np.float64).reshape(len(self.b2), self.n_rollouts, N_INPUTS)
        h = np.tanh(np.matmul(self.W1[:, None], o[..., None])[..., 0] + self.b1[:, None])
        z = np.matmul(self.w2[:, None, None, :], h[..., None])[..., 0, 0] + self.b2[:, None]
        return (0.5 * (1.0 + np.tanh(0.5 * z))).reshape(-1)

    def act(self, obs: np.ndarray) -> np.ndarray:
        return self.fraction(obs) * obs[:, 1] * self.X
