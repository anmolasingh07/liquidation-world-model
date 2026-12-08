"""Learned market model p(dS, fill_price | obs, n_shares), an ensemble of them, and a DreamMarket (see CONTRACT.md)."""

from __future__ import annotations

import os
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
from torch import nn

from market import MarketParams

OBS_COLS = ["t_left_frac", "x_left_frac", "last_return"]
_REQUIRED_COLS = ["episode_id", "step", *OBS_COLS, "n_shares", "dS", "fill_price"]
_MIN_LOGVAR, _MAX_LOGVAR = -12.0, 4.0  # bounds in standardized target units


def _require_S_prev(S_prev) -> np.ndarray:
    if S_prev is None:
        raise ValueError("S_prev (the pre-trade mid S_{k-1}) is required")
    return np.asarray(S_prev, dtype=np.float64).reshape(-1)


def _pre_trade_mid(df: pd.DataFrame, S0: float) -> np.ndarray:
    """S_{k-1} for every row, rebuilt per episode as S0 + sum of earlier dS. `df` must be sorted by (episode_id, step).

    Episodes may start mid-day (`TrueMarket.reset(x_frac, steps_left)` also starts at S0) but must be contiguous."""
    steps = df["step"].to_numpy()
    first = df.groupby("episode_id")["step"].transform("first").to_numpy()
    if not np.array_equal(steps - first, df.groupby("episode_id").cumcount().to_numpy()):
        raise ValueError("every episode must contain contiguous steps in order")
    return S0 + df.groupby("episode_id")["dS"].cumsum().to_numpy() - df["dS"].to_numpy()


class _MLP(nn.Module):
    def __init__(self, hidden: int, n_layers: int):
        super().__init__()
        layers, d = [], 4
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        layers.append(nn.Linear(d, 4))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _head(self.net(z))


def _head(out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Split raw outputs (..., 4) into mean and soft-bounded log variance, each (..., 2)."""
    mean, logvar = out[..., :2], out[..., 2:]
    logvar = _MAX_LOGVAR - nn.functional.softplus(_MAX_LOGVAR - logvar)
    logvar = _MIN_LOGVAR + nn.functional.softplus(logvar - _MIN_LOGVAR)
    return mean, logvar


def _stacked_forward(nets: list[_MLP], z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One batched pass of K same-shaped MLPs: z has shape (K, B, 4); returns mean, logvar of shape (K, B, 2)."""
    h = z
    for layers in zip(*(n.net for n in nets)):
        if isinstance(layers[0], nn.Linear):
            W = torch.stack([layer.weight for layer in layers])
            b = torch.stack([layer.bias for layer in layers])
            h = torch.baddbmm(b.unsqueeze(1), h, W.transpose(1, 2))
        else:
            h = layers[0](h)
    return _head(h)


class WorldModel:
    """MLP on (t_left_frac, x_left_frac, last_return, n_shares / X) -> diagonal Gaussian over (dS, fill_price).

    The fill head is parameterized relative to the pre-trade mid, i.e. it models `fill_price - S_{k-1}`
    (obs carries no price level). `fit` rebuilds `S_{k-1}` per episode from `params.S0` and the buffer's `dS`.
    """

    def __init__(
        self,
        params: MarketParams | None = None,
        seed: int = 0,
        hidden: int = 64,
        n_layers: int = 2,
        epochs: int = 10,
        batch_size: int = 1024,
        lr: float = 3e-3,
        device: str = "cpu",
    ):
        self.params = params if params is not None else MarketParams()
        self.seed = seed
        self.config = dict(hidden=hidden, n_layers=n_layers, epochs=epochs, batch_size=batch_size, lr=lr)
        self.device = torch.device(device)
        self.rng = np.random.default_rng(seed)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.net = _MLP(hidden, n_layers)
        self.net.eval()
        self.in_mean = np.zeros(4)
        self.in_std = np.ones(4)
        self.out_mean = np.zeros(2)
        self.out_std = np.ones(2)

    # ---- data -----------------------------------------------------------------------------------
    def _features(self, obs: np.ndarray, n_shares: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float64).reshape(-1, 3)
        n = np.asarray(n_shares, dtype=np.float64).reshape(-1, 1)
        return np.concatenate([obs, n / self.params.X], axis=1)

    # ---- training -------------------------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> WorldModel:
        missing = set(_REQUIRED_COLS) - set(df.columns)
        if missing:
            raise ValueError(f"buffer is missing columns: {sorted(missing)}")
        df = df.sort_values(["episode_id", "step"], kind="stable")
        S_prev = _pre_trade_mid(df, self.params.S0)
        feats = self._features(df[OBS_COLS].to_numpy(), df["n_shares"].to_numpy())
        targets = np.stack([df["dS"].to_numpy(), df["fill_price"].to_numpy() - S_prev], axis=1)

        self.in_mean, self.in_std = feats.mean(0), feats.std(0) + 1e-8
        self.out_mean, self.out_std = targets.mean(0), targets.std(0) + 1e-8
        z = torch.as_tensor((feats - self.in_mean) / self.in_std, dtype=torch.float32, device=self.device)
        y = torch.as_tensor((targets - self.out_mean) / self.out_std, dtype=torch.float32, device=self.device)

        cfg = self.config
        net = self.net.to(self.device)
        net.train()
        opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
        n_batches = max(1, int(np.ceil(len(z) / cfg["batch_size"])))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=cfg["epochs"] * n_batches)
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(cfg["epochs"]):
            perm = torch.randperm(len(z), generator=gen).to(self.device)
            for idx in perm.split(cfg["batch_size"]):
                mean, logvar = net(z[idx])
                loss = 0.5 * (logvar + (y[idx] - mean) ** 2 * torch.exp(-logvar)).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        self.net = net.cpu().eval()
        return self

    # ---- inference ------------------------------------------------------------------------------
    def predict(self, obs: np.ndarray, n_shares, S_prev) -> tuple[np.ndarray, np.ndarray]:
        """Batched Gaussian moments. Returns `(mean, var)`, each of shape `(B, 2)` with columns `(dS, fill_price)`.

        `obs` has shape `(3,)` or `(B, 3)`; `S_prev` is the pre-trade mid (scalar or shape `(B,)`); `None` raises ValueError.
        """
        S_prev = _require_S_prev(S_prev)
        feats = self._features(obs, n_shares)
        z = torch.as_tensor((feats - self.in_mean) / self.in_std, dtype=torch.float32)
        with torch.no_grad():
            mean, logvar = self.net(z)
        mean = mean.double().numpy() * self.out_std + self.out_mean
        var = np.exp(logvar.double().numpy()) * self.out_std**2
        mean[:, 1] += S_prev
        return mean, var

    def sample(self, obs: np.ndarray, n_shares: float, temperature: float, S_prev: float) -> tuple[float, float]:
        """Draw `(dS, fill_price)` given pre-trade mid `S_prev`; the variance is multiplied by `temperature` (0 returns the mean)."""
        _require_S_prev(S_prev)
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        mean, var = self.predict(obs, n_shares, S_prev)
        draw = mean[0] + np.sqrt(temperature * var[0]) * self.rng.standard_normal(2)
        return float(draw[0]), float(draw[1])

    def batch_noise(self, n_draws: int, temperature: float) -> np.ndarray:
        """The noise `n_draws` consecutive `sample` calls would draw from `self.rng`, shape `(n_draws, 2)`."""
        return self.rng.standard_normal((n_draws, 2))

    def sample_batch(self, obs: np.ndarray, n_shares, temperature: float, S_prev, noise: np.ndarray):
        """Batched `sample` with pre-drawn `noise` rows (from `batch_noise`): returns `(dS, fill_price)`, each `(B,)`."""
        mean, var = self.predict(obs, n_shares, S_prev)
        draw = mean + np.sqrt(temperature * var) * noise
        return draw[:, 0], draw[:, 1]

    # ---- persistence ----------------------------------------------------------------------------
    def _state(self) -> dict:
        return {
            "params": asdict(self.params),
            "seed": self.seed,
            "config": self.config,
            "state_dict": self.net.state_dict(),
            "norm": {k: getattr(self, k).tolist() for k in ("in_mean", "in_std", "out_mean", "out_std")},
            "rng_state": self.rng.bit_generator.state,
        }

    @classmethod
    def _from_state(cls, state: dict, device: str = "cpu") -> WorldModel:
        model = cls(MarketParams(**state["params"]), seed=state["seed"], device=device, **state["config"])
        model.net.load_state_dict(state["state_dict"])
        for k, v in state["norm"].items():
            setattr(model, k, np.asarray(v, dtype=np.float64))
        model.rng.bit_generator.state = state["rng_state"]
        return model

    def save(self, path: str | os.PathLike) -> None:
        torch.save(self._state(), path)

    @classmethod
    def load(cls, path: str | os.PathLike, device: str = "cpu") -> WorldModel:
        return cls._from_state(torch.load(path, weights_only=True), device=device)


class Ensemble:
    """K independently seeded WorldModels, each fit on a bootstrap resample of the episodes.

    Implements the WorldModel interface. `sample` picks one member uniformly per call
    (temperature 0 returns the average member mean); `disagreement` is the std across member means.
    """

    def __init__(self, K: int = 5, params: MarketParams | None = None, seed: int = 0, **model_kwargs):
        if K < 2:
            raise ValueError("an ensemble needs K >= 2")
        self.params = params if params is not None else MarketParams()
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        member_seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(K)]
        self.members = [WorldModel(self.params, seed=s, **model_kwargs) for s in member_seeds]

    @property
    def K(self) -> int:
        return len(self.members)

    def fit(self, df: pd.DataFrame) -> Ensemble:
        rows_by_episode = df.groupby("episode_id").indices
        episodes = np.array(list(rows_by_episode))
        for m in self.members:
            boot = np.random.default_rng(m.seed).choice(episodes, size=len(episodes), replace=True)
            rows = [rows_by_episode[e] for e in boot]
            part = df.iloc[np.concatenate(rows)].copy()
            part["episode_id"] = np.repeat(np.arange(len(boot), dtype=np.int64), [len(r) for r in rows])
            m.fit(part)
        return self

    def predict_members(self, obs: np.ndarray, n_shares, S_prev) -> tuple[np.ndarray, np.ndarray]:
        """Member moments, each of shape `(K, B, 2)`."""
        preds = [m.predict(obs, n_shares, S_prev) for m in self.members]
        return np.stack([p[0] for p in preds]), np.stack([p[1] for p in preds])

    def predict(self, obs: np.ndarray, n_shares, S_prev) -> tuple[np.ndarray, np.ndarray]:
        """Moments of the uniform mixture over members, each of shape `(B, 2)`."""
        means, vars_ = self.predict_members(obs, n_shares, S_prev)
        mean = means.mean(0)
        return mean, vars_.mean(0) + means.var(0)

    def disagreement(self, obs: np.ndarray, n_shares) -> np.ndarray:
        """Std across member means for `(dS, fill_price)`: shape `(2,)` for a single obs, `(B, 2)` for a batch.

        A shift of `S_prev` moves every member's fill mean equally, so the result does not depend on it.
        """
        means, _ = self.predict_members(obs, n_shares, S_prev=0.0)
        d = means.std(0)
        return d[0] if np.asarray(obs).ndim == 1 else d

    def sample(self, obs: np.ndarray, n_shares: float, temperature: float, S_prev: float) -> tuple[float, float]:
        _require_S_prev(S_prev)
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        means, vars_ = self.predict_members(obs, n_shares, S_prev)
        if temperature == 0:
            mean = means[:, 0].mean(0)
            return float(mean[0]), float(mean[1])
        i = self.rng.integers(self.K)
        draw = means[i, 0] + np.sqrt(temperature * vars_[i, 0]) * self.rng.standard_normal(2)
        return float(draw[0]), float(draw[1])

    # ---- batched path (one stacked forward pass over all K members) -------------------------------
    def predict_members_stacked(self, obs: np.ndarray, n_shares, S_prev) -> tuple[np.ndarray, np.ndarray]:
        """`predict_members` computed in a single batched forward pass of all members, each `(K, B, 2)`."""
        S_prev = _require_S_prev(S_prev)
        feats = self.members[0]._features(obs, n_shares)
        z = np.stack([(feats - m.in_mean) / m.in_std for m in self.members])
        with torch.inference_mode():
            mean, logvar = _stacked_forward([m.net for m in self.members], torch.as_tensor(z, dtype=torch.float32))
        out_mean = np.stack([m.out_mean for m in self.members])[:, None]
        out_std = np.stack([m.out_std for m in self.members])[:, None]
        mean = mean.double().numpy() * out_std + out_mean
        var = np.exp(logvar.double().numpy()) * out_std**2
        mean[..., 1] += S_prev
        return mean, var

    def disagreement_batch(self, obs: np.ndarray, n_shares) -> np.ndarray:
        """`disagreement` for a batch via `predict_members_stacked`, shape `(B, 2)`."""
        means, _ = self.predict_members_stacked(obs, n_shares, S_prev=0.0)
        return means.std(0)

    def batch_noise(self, n_draws: int, temperature: float) -> tuple[np.ndarray, np.ndarray] | None:
        """The (member index, noise) pairs `n_draws` consecutive `sample` calls would draw from `self.rng`.

        Returns `(idx (n_draws,), z (n_draws, 2))`, or None at temperature 0 (which draws nothing).
        """
        if temperature == 0:
            return None
        idx, z = np.empty(n_draws, dtype=np.int64), np.empty((n_draws, 2))
        for j in range(n_draws):
            idx[j] = self.rng.integers(self.K)
            z[j] = self.rng.standard_normal(2)
        return idx, z

    def sample_batch(self, obs: np.ndarray, n_shares, temperature: float, S_prev, noise):
        """Batched `sample` with pre-drawn `noise` (rows of `batch_noise`): returns `(dS, fill_price)`, each `(B,)`."""
        means, vars_ = self.predict_members_stacked(obs, n_shares, S_prev)
        if temperature == 0:
            mean = means.mean(0)
            return mean[:, 0], mean[:, 1]
        idx, z = noise
        rows = np.arange(means.shape[1])
        draw = means[idx, rows] + np.sqrt(temperature * vars_[idx, rows]) * z
        return draw[:, 0], draw[:, 1]

    # ---- epistemic dream mode: one member per episode, T scales its deviation from the ensemble mean ----
    def sample_epistemic(self, obs: np.ndarray, n_shares: float, temperature: float, S_prev: float, member: int):
        """Draw `(dS, fill_price)` = ensemble mean + T * (member mean - ensemble mean) + member std * N(0, 1)."""
        _require_S_prev(S_prev)
        means, vars_ = self.predict_members(obs, n_shares, S_prev)
        mean = means[:, 0].mean(0)
        draw = mean + temperature * (means[member, 0] - mean) + np.sqrt(vars_[member, 0]) * self.rng.standard_normal(2)
        return float(draw[0]), float(draw[1])

    def epistemic_noise(self, n_episodes: int, N: int) -> tuple[np.ndarray, np.ndarray]:
        """The draws of `n_episodes` epistemic DreamMarket episodes: `(member (n_episodes,), z (n_episodes, N, 2))`."""
        idx, z = np.empty(n_episodes, dtype=np.int64), np.empty((n_episodes, N, 2))
        for e in range(n_episodes):
            idx[e] = self.rng.integers(self.K)
            for k in range(N):
                z[e, k] = self.rng.standard_normal(2)
        return idx, z

    def sample_batch_epistemic(self, obs: np.ndarray, n_shares, temperature: float, S_prev, member: np.ndarray, z: np.ndarray):
        """Batched `sample_epistemic` with pre-drawn `member (B,)` and `z (B, 2)`."""
        means, vars_ = self.predict_members_stacked(obs, n_shares, S_prev)
        rows = np.arange(means.shape[1])
        mean = means.mean(0)
        draw = mean + temperature * (means[member, rows] - mean) + np.sqrt(vars_[member, rows]) * z
        return draw[:, 0], draw[:, 1]

    def save(self, path: str | os.PathLike) -> None:
        torch.save(
            {
                "params": asdict(self.params),
                "seed": self.seed,
                "rng_state": self.rng.bit_generator.state,
                "members": [m._state() for m in self.members],
            },
            path,
        )

    @classmethod
    def load(cls, path: str | os.PathLike, device: str = "cpu") -> Ensemble:
        state = torch.load(path, weights_only=True)
        ens = cls.__new__(cls)
        ens.params = MarketParams(**state["params"])
        ens.seed = state["seed"]
        ens.rng = np.random.default_rng()
        ens.rng.bit_generator.state = state["rng_state"]
        ens.members = [WorldModel._from_state(s, device=device) for s in state["members"]]
        return ens


DREAM_MODES = ("variance", "epistemic")


def _check_mode(world_model, mode: str) -> None:
    if mode not in DREAM_MODES:
        raise ValueError(f"mode must be one of {DREAM_MODES}")
    if mode == "epistemic" and not isinstance(world_model, Ensemble):
        raise ValueError("epistemic mode needs an Ensemble")


class DreamMarket:
    """A Market (same interface as TrueMarket) whose dS and fill_price come from `world_model.sample`.

    `seed` reseeds the world model's sampling RNG, so a factory building DreamMarkets with a fixed seed
    reproduces the same paths.

    `mode="variance"` (default): every step samples `world_model.sample(..., temperature)` (temperature scales the
    predicted variance). `mode="epistemic"` (Ensemble only): each episode draws one member at its first step;
    temperature scales that member's mean deviation from the ensemble mean, and the noise keeps the member's
    learned variance (temperature has no effect on price risk).
    """

    def __init__(
        self,
        world_model: WorldModel | Ensemble,
        temperature: float,
        params: MarketParams | None = None,
        seed: int = 0,
        mode: str = "variance",
    ):
        _check_mode(world_model, mode)
        self.world_model = world_model
        self.temperature = temperature
        self.params = params if params is not None else world_model.params
        self.seed = seed
        self.mode = mode
        world_model.rng = np.random.default_rng(seed)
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
        obs = self._obs()
        if self.mode == "epistemic" and self.k == 0:
            self.member = int(self.world_model.rng.integers(self.world_model.K))
        self.k += 1
        done = self.k == p.N
        n = self.x if done else float(np.clip(n_shares, 0.0, self.x))
        S_prev = self.S
        if self.mode == "epistemic":
            dS, fill_price = self.world_model.sample_epistemic(obs, n, self.temperature, S_prev, self.member)
        else:
            dS, fill_price = self.world_model.sample(obs, n, self.temperature, S_prev=S_prev)
        self.S = S_prev + dS
        self.x -= n
        self.last_return = dS / S_prev
        self.proceeds += n * fill_price
        info = {"n_shares": n, "dS": dS, "S": self.S, "step": self.k}
        if done:
            info["cost"] = p.X * p.S0 - self.proceeds
        return self._obs(), fill_price, done, info

    def batch(self, n_copies: int, n_rollouts: int) -> BatchDreamMarket:
        """`n_copies` fresh copies of this market (as constructed), each running `n_rollouts` episodes, stepped together."""
        return BatchDreamMarket(self.world_model, self.temperature, self.params, self.seed, n_rollouts, n_copies, self.mode)


class BatchDreamMarket:
    """Vectorised DreamMarket: `n_copies` fresh `DreamMarket(world_model, temperature, params, seed)`s, each running
    `n_rollouts` consecutive episodes, advanced together with one batched world-model call per step.

    Row `b` is episode `b % n_rollouts` of copy `b // n_rollouts` and gets exactly the random draws that episode
    would get from the unbatched market (they do not depend on the trades), so all copies share common random
    numbers. `reset()` returns obs of shape `(B, 3)`; `step(n_shares (B,))` returns `(obs (B, 3), fill (B,), done,
    info)` with `info` arrays of shape `(B,)` (and `cost` when done). Like DreamMarket, construction reseeds
    `world_model.rng` with `seed` (and then consumes the draws of all `n_rollouts` episodes).
    """

    def __init__(self, world_model, temperature: float, params: MarketParams | None = None, seed: int = 0,
                 n_rollouts: int = 1, n_copies: int = 1, mode: str = "variance"):
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        _check_mode(world_model, mode)
        self.mode = mode
        self.world_model = world_model
        self.temperature = temperature
        self.params = params if params is not None else world_model.params
        self.seed = seed
        self.n_rollouts, self.n_copies = n_rollouts, n_copies
        self.B = n_rollouts * n_copies
        world_model.rng = np.random.default_rng(seed)
        if mode == "epistemic":
            self.noise = world_model.epistemic_noise(n_rollouts, self.params.N)
        else:
            self.noise = world_model.batch_noise(n_rollouts * self.params.N, temperature)
        self._episode = np.tile(np.arange(n_rollouts), n_copies)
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

    def _noise_rows(self):
        if self.mode == "epistemic":
            idx, z = self.noise
            return idx[self._episode], z[self._episode, self.k - 1]
        j = self._episode * self.params.N + (self.k - 1)
        if self.noise is None:
            return None
        return tuple(a[j] for a in self.noise) if isinstance(self.noise, tuple) else self.noise[j]

    def step(self, n_shares: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool, dict]:
        p = self.params
        if self.k >= p.N:
            raise RuntimeError("episode is done; call reset()")
        obs = self._obs()
        self.k += 1
        done = self.k == p.N
        n = self.x.copy() if done else np.clip(np.asarray(n_shares, dtype=np.float64), 0.0, self.x)
        S_prev = self.S
        if self.mode == "epistemic":
            dS, fill_price = self.world_model.sample_batch_epistemic(obs, n, self.temperature, S_prev, *self._noise_rows())
        else:
            dS, fill_price = self.world_model.sample_batch(obs, n, self.temperature, S_prev, self._noise_rows())
        self.S = S_prev + dS
        self.x = self.x - n
        self.last_return = dS / S_prev
        self.proceeds = self.proceeds + n * fill_price
        info = {"n_shares": n, "dS": dS, "S": self.S, "step": self.k}
        if done:
            info["cost"] = p.X * p.S0 - self.proceeds
        return self._obs(), fill_price, done, info
