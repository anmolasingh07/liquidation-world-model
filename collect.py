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
def rollout(policy, market, n: int, source: str, start_id: int = 0) -> pd.DataFrame:
    """Run `n` episodes of `policy` on `market`; one row per step, episode ids from `start_id`."""
    cols = {c: [] for c in SCHEMA}
    for e in range(n):
        obs = market.reset()
        done = False
        while not done:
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


def main(n: int = 2000, path: str | os.PathLike = BUFFER_PATH, seed: int = 0) -> pd.DataFrame:
    """Write a fresh buffer of `n` random-policy episodes, replacing any existing one."""
    params = MarketParams()
    policy_seed, market_seed = (int(s) for s in np.random.SeedSequence(seed).generate_state(2))
    policy = RandomPolicy(params, seed=policy_seed)
    df = rollout(policy, TrueMarket(params, seed=market_seed), n, "random")
    _write(df, Path(path))
    return df


if __name__ == "__main__":
    df = main()
    print(f"wrote {len(df)} rows, {df['episode_id'].nunique()} episodes to {BUFFER_PATH}")
