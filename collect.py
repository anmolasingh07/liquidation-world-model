"""Collect TrueMarket transitions into the buffer parquet (schema in CONTRACT.md)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from market import MarketParams, TrueMarket

BUFFER_PATH = Path("data/buffer.parquet")

SCHEMA = {
    "episode_id": "int64",
    "step": "int32",
    "t_left_frac": "float64",
    "x_left_frac": "float64",
    "last_return": "float64",
    "n_shares": "float64",
    "dS": "float64",
    "fill_price": "float64",
    "done": "bool",
    "source": "string",
}


class RandomPolicy:
    """Sells `U(0, 2 * x_left / steps_left)` shares each step (TWAP pace on average), capped at `max_frac * X`."""

    def __init__(self, params: MarketParams | None = None, seed: int = 0, max_frac: float = 0.10):
        self.params = params if params is not None else MarketParams()
        self.max_frac = max_frac
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> float:
        p = self.params
        steps_left = max(round(obs[0] * p.N), 1)
        x_left = obs[1] * p.X
        return float(min(self.rng.uniform(0.0, 2.0 * x_left / steps_left), self.max_frac * p.X))


@torch.inference_mode()
def rollout(
    policy, market, n: int, source: str, start_id: int = 0, starts=None, max_steps: int | None = None
) -> pd.DataFrame:
    """Run `n` episodes of `policy` on `market`; one row per step, episode ids from `start_id`.

    `starts`, if given, is a length-`n` sequence of `market.reset` argument tuples, e.g. `(x_frac, steps_left, last_return)`.
    `max_steps`, if given, stops recording an episode after that many steps (its last row then has `done = False`).
    """
    cols = {c: [] for c in SCHEMA}
    for e in range(n):
        obs = market.reset() if starts is None else market.reset(*starts[e])
        done, steps = False, 0
        while not done and (max_steps is None or steps < max_steps):
            steps += 1
            next_obs, fill_price, done, info = market.step(policy.act(obs))
            cols["episode_id"].append(start_id + e)
            cols["step"].append(info["step"])
            cols["t_left_frac"].append(obs[0])
            cols["x_left_frac"].append(obs[1])
            cols["last_return"].append(obs[2])
            cols["n_shares"].append(info["n_shares"])
            cols["dS"].append(info["dS"])
            cols["fill_price"].append(fill_price)
            cols["done"].append(done)
            cols["source"].append(source)
            obs = next_obs
    return pd.DataFrame(cols).astype(SCHEMA)


def append_episodes(
    policy,
    n: int,
    source: str,
    path: str | os.PathLike = BUFFER_PATH,
    params: MarketParams | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Run `n` TrueMarket episodes of `policy` and append them to the buffer at `path`.

    Episode ids continue after the largest id already in the buffer. The market seed
    defaults to the first new episode id, so successive appends see fresh noise.
    Returns the new rows.
    """
    path = Path(path)
    old = pd.read_parquet(path).astype(SCHEMA) if path.exists() else None
    start_id = 0 if old is None or old.empty else int(old["episode_id"].max()) + 1
    market = TrueMarket(params, seed=start_id if seed is None else seed)
    new = rollout(policy, market, n, source, start_id)
    out = new if old is None else pd.concat([old, new], ignore_index=True).astype(SCHEMA)
    _write(out, path)
    return new


def _write(df: pd.DataFrame, path: Path) -> None:
    """Write via a temp file + atomic rename so an interrupted write never loses the old buffer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def random_starts(n_rows: int, params: MarketParams, seed: int, max_steps: int | None = None) -> list[tuple[float, int, float]]:
    """Episode starts `(x_frac ~ U(0, 1], steps_left ~ U{1..N}, last_return)` for `TrueMarket.reset`.

    Mid-day starts (`steps_left < N`) draw `last_return = sigma * sqrt(tau) * z / S0`, `z ~ N(0, 1)`, the true one-step
    return from `S0` without impact; full-day starts keep 0. Each episode records `min(steps_left, max_steps)` rows;
    the total is exactly `n_rows` (the last episode is shortened to fit)."""
    p = params
    rng = np.random.default_rng(seed)
    cap = p.N if max_steps is None else max_steps
    starts, total = [], 0
    while total < n_rows:
        steps_left = int(rng.integers(1, p.N + 1))
        x_frac = 1.0 - float(rng.uniform())
        z = float(rng.standard_normal())
        if total + min(steps_left, cap) > n_rows:
            steps_left = n_rows - total
        last_return = 0.0 if steps_left == p.N else p.sigma * np.sqrt(p.tau) * z / p.S0
        starts.append((x_frac, steps_left, last_return))
        total += min(steps_left, cap)
    return starts


def main(n_rows: int = 500_000, path: str | os.PathLike = BUFFER_PATH, seed: int = 0, max_steps: int = 2) -> pd.DataFrame:
    """Write a fresh buffer of exactly `n_rows` random-policy rows, replacing any existing one. Each episode starts
    from `random_starts` (inventory fraction in (0, 1], steps left in [1, N]) and records at most `max_steps` steps;
    the forced sale only happens if the episode reaches the last step within them."""
    params = MarketParams()
    policy_seed, market_seed, start_seed = (int(s) for s in np.random.SeedSequence(seed).generate_state(3))
    starts = random_starts(n_rows, params, start_seed, max_steps=max_steps)
    policy = RandomPolicy(params, seed=policy_seed)
    market = TrueMarket(params, seed=market_seed)
    df = rollout(policy, market, len(starts), "random", starts=starts, max_steps=max_steps)
    _write(df, Path(path))
    return df


if __name__ == "__main__":
    df = main()
    print(f"wrote {len(df)} rows, {df['episode_id'].nunique()} episodes to {BUFFER_PATH}")
