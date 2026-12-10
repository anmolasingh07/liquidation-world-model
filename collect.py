"""Collect TrueMarket transitions into the buffer parquet (schema in CONTRACT.md)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from market import SQRT_FILL_NOISE, MarketParams, TrueMarket

BUFFER_PATH = Path("data/buffer.parquet")
SQRT_BUFFER_PATH = Path("data/buffer_sqrt.parquet")
SQRT_BUFFER_INTRADAY = 2.0  # buffer_sqrt volume profile, see market.volume_profile
SQRT_BUFFER_MAX_FRAC = 0.35  # buffer_sqrt RandomPolicy cap, fraction of X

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


def main(
    n_rows: int = 500_000,
    path: str | os.PathLike = BUFFER_PATH,
    seed: int = 0,
    max_steps: int = 2,
    impact: str = "linear",
    fill_noise: float = 0.0,
    intraday: float = 0.0,
    max_frac: float = 0.10,
) -> pd.DataFrame:
    """Write a fresh buffer of exactly `n_rows` random-policy rows, replacing any existing one. Each episode starts
    from `random_starts` (inventory fraction in (0, 1], steps left in [1, N]) and records at most `max_steps` steps;
    the forced sale only happens if the episode reaches the last step within them. `impact`, `fill_noise` and
    `intraday` select the TrueMarket (defaults: the linear market); `max_frac` is the RandomPolicy trade cap."""
    params = MarketParams()
    policy_seed, market_seed, start_seed = (int(s) for s in np.random.SeedSequence(seed).generate_state(3))
    starts = random_starts(n_rows, params, start_seed, max_steps=max_steps)
    policy = RandomPolicy(params, seed=policy_seed, max_frac=max_frac)
    market = TrueMarket(params, seed=market_seed, impact=impact, fill_noise=fill_noise, intraday=intraday)
    df = rollout(policy, market, len(starts), "random", starts=starts, max_steps=max_steps)
    _write(df, Path(path))
    return df


def main_sqrt(
    n_rows: int = 500_000,
    path: str | os.PathLike = SQRT_BUFFER_PATH,
    seed: int = 0,
    max_steps: int = 2,
    intraday: float = SQRT_BUFFER_INTRADAY,
    max_frac: float = SQRT_BUFFER_MAX_FRAC,
) -> pd.DataFrame:
    """`main` in the square-root market (`impact="sqrt"`, `fill_noise=SQRT_FILL_NOISE`) with an intraday volume profile
    and a raised trade cap (defaults intraday = 2, 35% of X), written to data/buffer_sqrt.parquet."""
    return main(n_rows, path, seed, max_steps, impact="sqrt", fill_noise=SQRT_FILL_NOISE, intraday=intraday, max_frac=max_frac)


def coverage(df: pd.DataFrame, params: MarketParams | None = None, bins: int = 20, max_frac: float = 0.10) -> dict:
    """Coverage of a buffer: rows, episodes, done rows, and pre-trade rows per cell of the N x bins grid
    (steps left = rint(t_left_frac * N) in 1..N, x_left_frac bin floor(x_left_frac * bins) clipped to bins - 1) as an
    (N, bins) array `cells[steps_left - 1, x_bin]` with its min/median/max, plus the share of non-done steps
    executed at the `max_frac * X` cap."""
    p = params if params is not None else MarketParams()
    t = np.rint(df["t_left_frac"].to_numpy() * p.N).astype(int) - 1
    x = np.clip(np.floor(df["x_left_frac"].to_numpy() * bins + 1e-9).astype(int), 0, bins - 1)
    cells = np.zeros((p.N, bins), dtype=np.int64)
    np.add.at(cells, (t, x), 1)
    live = ~df["done"].to_numpy()
    at_cap = np.isclose(df["n_shares"].to_numpy()[live], max_frac * p.X)
    return {"rows": len(df), "episodes": int(df["episode_id"].nunique()), "done_rows": int((~live).sum()),
            "cells": cells, "cell_min": int(cells.min()), "cell_median": float(np.median(cells)), "cell_max": int(cells.max()),
            "cells_under_500": int((cells < 500).sum()), "cap_share": float(at_cap.mean())}


if __name__ == "__main__":
    import sys

    sqrt = "--sqrt" in sys.argv[1:]
    df = main_sqrt() if sqrt else main()
    max_frac = SQRT_BUFFER_MAX_FRAC if sqrt else 0.10
    cov = coverage(df, max_frac=max_frac)
    print(f"wrote {cov['rows']} rows, {cov['episodes']} episodes ({cov['done_rows']} done) to "
          f"{SQRT_BUFFER_PATH if sqrt else BUFFER_PATH}")
    print(f"rows per (t_left, x_left) cell: min {cov['cell_min']}, median {cov['cell_median']:.0f}, max {cov['cell_max']}, "
          f"{cov['cells_under_500']} cells under 500; {cov['cap_share']:.1%} of non-final steps at the {max_frac:.0%} cap")
