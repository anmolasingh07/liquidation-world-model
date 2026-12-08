"""Train a Controller with CMA-ES on any Market (TrueMarket or DreamMarket), see CONTRACT.md."""

from __future__ import annotations

import argparse
from typing import Callable

import cma
import numpy as np

from controller import Controller
from market import MarketParams, TrueMarket


def rollout_costs(policy, market, n_paths: int) -> np.ndarray:
    costs = np.empty(n_paths)
    for i in range(n_paths):
        obs, done = market.reset(), False
        while not done:
            obs, _, done, info = market.step(policy.act(obs))
        costs[i] = info["cost"]
    return costs


def evaluate(policy, market_factory: Callable[[], object], n_paths: int) -> dict:
    market = market_factory()
    costs = rollout_costs(policy, market, n_paths)
    mean, var = float(np.mean(costs)), float(np.var(costs, ddof=1))
    return {"mean": mean, "var": var, "objective": mean + market.params.lam * var}


def train(
    market_factory: Callable[[int], object],
    params: MarketParams | None = None,
    generations: int = 300,
    popsize: int = 64,
    n_rollouts: int = 16,
    sigma0: float = 0.5,
    sigma_decay: float = 0.98,
    init_bias: float = -3.0,
    seed: int = 0,
    verbose: bool = False,
) -> tuple[Controller, list[float]]:
    """Minimise mean(IS) + lam * var(IS) (i.e. maximise its negative) over Controller parameters.

    `market_factory(seed)` must return a fresh Market seeded with `seed`. Within a generation every
    candidate is scored on the same seed (common random numbers); seeds change every generation.
    16-rollout fitness is very noisy, so sigma is shrunk by `sigma_decay` each generation on top of
    CMA-ES's own adaptation, and the returned controller uses the average of the CMA-ES means over
    the second half of the run. `init_bias` starts the sigmoid output near TWAP (sigmoid(-3) ~ 1/N).
    Returns that controller and the per-generation best fitness history.
    """
    params = params if params is not None else MarketParams()
    rng = np.random.default_rng(seed)
    x0 = np.zeros(Controller.n_params)
    x0[-1] = init_bias
    es = cma.CMAEvolutionStrategy(
        x0,
        sigma0,
        {"popsize": popsize, "seed": int(rng.integers(1, 2**31 - 1)), "verbose": -9},
    )
    history, means = [], []
    for _ in range(generations):
        gen_seed = int(rng.integers(2**31 - 1))
        thetas = es.ask()
        fitness = [
            evaluate(Controller.from_params(th, X=params.X), lambda: market_factory(gen_seed), n_rollouts)["objective"]
            for th in thetas
        ]
        es.tell(thetas, fitness)
        es.sigma *= sigma_decay
        means.append(es.mean.copy())
        history.append(min(fitness))
        if verbose:
            print(f"gen {len(history):4d}  best {history[-1]:.1f}  sigma {es.sigma:.3g}")
    theta = np.mean(means[len(means) // 2 :], axis=0)
    return Controller.from_params(theta, X=params.X), history


def holdings(policy, params: MarketParams) -> np.ndarray:
    """Holdings path of a policy that ignores `last_return` (the path is then deterministic)."""
    m = TrueMarket(params, seed=0)
    obs, x, done = m.reset(), [params.X], False
    while not done:
        obs, _, done, _ = m.step(policy.act(obs))
        x.append(m.x)
    return np.array(x)


def main() -> None:
    from ac import objective, optimal_holdings

    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="controller_real.npy")
    args = ap.parse_args()
    p = MarketParams()
    ctrl, _ = train(lambda s: TrueMarket(p, seed=s), p, generations=args.generations, seed=args.seed, verbose=True)
    np.save(args.out, ctrl.theta)
    ac_obj = objective(p, optimal_holdings(p))
    c_obj = objective(p, holdings(ctrl, p))
    print(f"C_real objective {c_obj:.1f}  AC optimum {ac_obj:.1f}  gap {100 * (c_obj / ac_obj - 1):.3f}%")


if __name__ == "__main__":
    main()
