"""v2 experiment: 5-member Ensemble on ALL rows of the 500k-row mid-day buffer, epistemic T=1.0 (beta=0) dream
controllers and C_real for seeds 0-4, all scored on the same 20,000 CRN TrueMarket paths.

Uses only the repo modules (world_model, train, controller, evaluate, plots, plus run_experiment's diagnostics) and
the batched path (train.train on BatchTrueMarket / BatchDreamMarket; controllers scored with batch_evaluate).
Writes everything to results_v2/ (results.json, results.md, plots, models, controllers); results/ is only read.

    .venv/bin/python run_v2.py [--workers 8] [--generations 300] [--report-only]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch

import ac
from controller import Controller, ControllerBatch
from evaluate import batch_evaluate, batch_rollout, benchmarks, decompose, plugin_ac
from market import MarketParams, TrueMarket
from plots import plot_holdings
from run_experiment import impact_slopes, learned_sigma, max_trade_pct, mean_se
from train import train
from world_model import OBS_COLS, DreamMarket, Ensemble

SEEDS = [0, 1, 2, 3, 4]  # world-model seed == CMA-ES (train) seed
EVAL_TRUE = 1  # TrueMarket seed of the 20,000 CRN scoring paths (as v1)
EVAL_DREAM = 2  # DreamMarket seed for dream objectives (as v1)
BOOT_SEED = 3  # episode resampling for the bootstrap SEs (as v1)
N_BOOT = 30
N_EVAL = 20_000
K = 5
TEMPERATURE = 1.0
MODE = "epistemic"
X_BIN = 0.05  # coverage cells: one t_left_frac value x one x_left_frac bin of this width
MIN_CELL_ROWS = 500
V1_GAP = "epistemic_T1.0"

P = MarketParams()
BUFFER = Path("data/buffer.parquet")
V1 = Path("results/results.json")
OUT = Path("results_v2")
MODELS = OUT / "models"
CTRLS = OUT / "controllers"


def set_out(out: str) -> None:
    global OUT, MODELS, CTRLS
    OUT = Path(out)
    MODELS, CTRLS = OUT / "models", OUT / "controllers"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def true_batch(n: int = N_EVAL):
    return TrueMarket(P, seed=EVAL_TRUE).batch(1, n)


# ---- world models --------------------------------------------------------------------------------
def diagnostics(ens: Ensemble, df: pd.DataFrame) -> dict:
    s = impact_slopes(ens)
    return {"gamma": s["gamma_0_10"], "eta": s["eta_0_10"], "sigma": learned_sigma(ens, df)["total"],
            "sigma_aleatoric": learned_sigma(ens, df)["aleatoric"], "slopes": s}


def fit_job(s: int, out: str) -> dict:
    torch.set_num_threads(1)
    set_out(out)
    buf = pd.read_parquet(BUFFER)
    path = MODELS / f"ens_s{s}.pt"
    ens = Ensemble(K=K, params=P, seed=s).fit(buf)
    ens.save(path)
    return {"seed": s, "path": str(path), "sha256": sha(path), "rows": len(buf), **diagnostics(ens, buf)}


def boot_job(j: int) -> dict:
    """Seed-0 Ensemble refit on bootstrap replicate j of the buffer (episodes resampled with replacement)."""
    torch.set_num_threads(1)
    df = pd.read_parquet(BUFFER)
    rows_by_episode = df.groupby("episode_id").indices
    episodes = np.array(list(rows_by_episode))
    boot = np.random.default_rng([BOOT_SEED, j]).choice(episodes, size=len(episodes), replace=True)
    rows = [rows_by_episode[e] for e in boot]
    part = df.iloc[np.concatenate(rows)].copy()
    part["episode_id"] = np.repeat(np.arange(len(boot), dtype=np.int64), [len(r) for r in rows])
    return diagnostics(Ensemble(K=K, params=P, seed=SEEDS[0]).fit(part), part)


# ---- controllers ---------------------------------------------------------------------------------
def ctrl_job(spec: dict, out: str) -> dict:
    """Train with train.train (C_real's CMA-ES settings) on the batched market, score on the CRN paths (batched)."""
    torch.set_num_threads(1)
    set_out(out)
    cache = CTRLS / f"{spec['name']}.json"
    if cache.exists() and (cached := json.loads(cache.read_text()))["spec"] == spec:
        return cached
    t0 = time.time()
    if spec["market"] == "true":
        factory = lambda s: TrueMarket(P, seed=s)
    else:
        ens = Ensemble.load(spec["model"])
        factory = lambda s: DreamMarket(ens, spec["temperature"], seed=s, mode=spec["mode"])
    ctrl, history = train(factory, P, generations=spec["generations"], seed=spec["train_seed"])
    one = ControllerBatch(ctrl.theta, N_EVAL, X=P.X)
    holdings, costs = batch_rollout(one, true_batch())
    res = {"spec": spec, "theta": ctrl.theta.tolist(), "final_best_fitness": history[-1],
           "real": batch_evaluate(one, true_batch()), "holdings": holdings[0].tolist(),
           "holdings_all_paths_identical": bool(np.allclose(holdings, holdings[0])),
           "max_trade_pct": max_trade_pct(holdings[0])}
    if spec["market"] == "dream":
        res["dream"] = batch_evaluate(one, DreamMarket(ens, spec["temperature"], seed=EVAL_DREAM, mode=spec["mode"]).batch(1, N_EVAL))
    res["seconds"] = time.time() - t0
    cache.write_text(json.dumps(res, indent=1))
    print(f"[done] {spec['name']}: real {res['real']['objective']:.1f} ({res['seconds']:.0f}s)", flush=True)
    return res


def c_real_spec(s: int, G: int) -> dict:
    return {"name": f"c_real_s{s}", "market": "true", "generations": G, "train_seed": s}


def dream_spec(s: int, G: int, model: dict) -> dict:
    return {"name": f"dream_s{s}", "market": "dream", "model": model["path"], "model_sha256": model["sha256"],
            "temperature": TEMPERATURE, "beta": 0.0, "mode": MODE, "generations": G, "train_seed": s}


# ---- coverage ------------------------------------------------------------------------------------
def cells(t_left_frac: np.ndarray, x_left_frac: np.ndarray) -> np.ndarray:
    n_x = int(round(1 / X_BIN))
    ti = np.rint(np.asarray(t_left_frac) * P.N).astype(int)  # 1..N steps left
    xi = np.clip(np.floor(np.asarray(x_left_frac) / X_BIN + 1e-9).astype(int), 0, n_x - 1)
    return ti * n_x + xi


def buffer_cell_counts(buf: pd.DataFrame) -> dict[int, int]:
    c, n = np.unique(cells(buf["t_left_frac"].to_numpy(), buf["x_left_frac"].to_numpy()), return_counts=True)
    return dict(zip(c.tolist(), n.tolist()))


def coverage(policy, counts: dict[int, int]) -> dict:
    """Share of the pre-trade states (t_left_frac, x_left_frac) the policy visits on the CRN TrueMarket paths that
    fall in buffer cells with >= MIN_CELL_ROWS rows, plus the per-step cell counts."""
    holdings, _ = batch_rollout(policy, true_batch())
    t = np.broadcast_to((P.N - np.arange(P.N)) / P.N, (len(holdings), P.N))  # before step k = 1..N
    x = holdings[:, :-1] / P.X
    n = np.vectorize(lambda c: counts.get(int(c), 0))(cells(t, x))
    per_step = n[0].tolist() if np.all(n == n[0]) else None
    return {"share": float((n >= MIN_CELL_ROWS).mean()), "min_cell_rows": int(n.min()),
            "per_step_cell_rows": per_step, "thin_steps": [k + 1 for k in range(P.N) if (n[:, k] < MIN_CELL_ROWS).mean() > 0.5]}


class StaticBatch:
    """Static schedule as a batched policy (the StaticSchedule rule row by row), for coverage of AC / plug-in AC."""

    def __init__(self, holdings: np.ndarray):
        self.h = np.asarray(holdings, dtype=np.float64)

    def act(self, obs: np.ndarray) -> np.ndarray:
        k = P.N - np.rint(obs[:, 0] * P.N).astype(int)
        return np.maximum(obs[:, 1] * P.X - self.h[k + 1], 0.0)


# ---- stats ---------------------------------------------------------------------------------------
def paired(a, b, label: str) -> dict:
    """Paired-by-seed test of a - b at 2 SE."""
    d = mean_se(np.subtract(a, b))
    return {"test": label, "diff": d["mean"], "se": d["se"], "n": d["n"], "per_seed": np.subtract(a, b).tolist(),
            "significant_2se": bool(abs(d["mean"]) > 2 * d["se"])}


def compute(fits: list[dict], boots: list[dict], ctrls: dict, bench: dict, plug: dict, buf: pd.DataFrame, G: int) -> dict:
    v1 = json.loads(V1.read_text())
    opt = bench["ac"]["objective"]
    real = lambda n: ctrls[n]["real"]["objective"]
    c_real = [real(f"c_real_s{s}") for s in SEEDS]
    dream = [real(f"dream_s{s}") for s in SEEDS]
    gaps = [decompose(d, c, opt)["world_model"] for d, c in zip(dream, c_real)]
    v1_gaps = v1["seed_study"]["gaps"][V1_GAP]
    plug_obj = bench["plugin_ac"]["objective"]

    learned = {}
    for k in ("gamma", "eta", "sigma"):
        learned[k] = {"truth": getattr(P, k), "seed0": fits[0][k], "per_seed": [f[k] for f in fits],
                      "across_seeds": mean_se([f[k] for f in fits]),
                      "bootstrap_se": float(np.std([b[k] for b in boots], ddof=1)), "n_boot": len(boots)}
    v1_learned = {name: {"rows": v1[step]["rows"], "gamma": v1[step]["slopes"]["gamma_0_10"], "eta": v1[step]["slopes"]["eta_0_10"],
                         "sigma": v1[step]["sigma"]["total"], "gamma_se": v1["boot_se"][name]["gamma_0_10"],
                         "eta_se": v1["boot_se"][name]["eta_0_10"], "sigma_se": None}
                  for name, step in (("m_main", "step1"), ("m_all", "step6"))}

    counts = buffer_cell_counts(buf)
    cov = {f"dream_s{s}": coverage(ControllerBatch(np.asarray(ctrls[f"dream_s{s}"]["theta"]), N_EVAL, X=P.X), counts) for s in SEEDS}
    cov |= {f"c_real_s{s}": coverage(ControllerBatch(np.asarray(ctrls[f"c_real_s{s}"]["theta"]), N_EVAL, X=P.X), counts) for s in SEEDS}
    cov["plugin_ac"] = coverage(StaticBatch(plug["holdings"]), counts)
    cov["ac"] = coverage(StaticBatch(ac.optimal_holdings(P)), counts)

    gap_ms = mean_se(gaps)
    tests = [paired(gaps, v1_gaps, "v2 gap - v1 epistemic T=1.0 gap"),
             paired(dream, [plug_obj] * len(SEEDS), "dream - plug-in AC (real objective)"),
             paired(dream, c_real, "dream - C_real (real objective) = v2 world_model gap"),
             paired(c_real, [plug_obj] * len(SEEDS), "C_real - plug-in AC (real objective)")]
    return {
        "seeds": SEEDS, "generations": G, "n_eval": N_EVAL, "K": K, "temperature": TEMPERATURE, "beta": 0.0, "mode": MODE,
        "eval_true_seed": EVAL_TRUE, "eval_dream_seed": EVAL_DREAM, "bootstrap_seed": BOOT_SEED,
        "buffer": {"path": str(BUFFER), "sha256": sha(BUFFER), "rows": len(buf), "episodes": int(buf["episode_id"].nunique()),
                   "done_rows": int(buf["done"].sum())},
        "learned": learned, "v1_learned": v1_learned, "world_models": fits, "bootstrap": boots,
        "bench": bench, "plugin_ac": {k: plug[k] for k in ("estimates", "se", "n_rows")} | {"holdings": plug["holdings"].tolist()},
        "c_real": {"per_seed": c_real, **mean_se(c_real), "v1_per_seed": v1["seed_study"]["c_real"],
                   "matches_v1": bool(np.allclose(c_real, v1["seed_study"]["c_real"], rtol=0, atol=1e-6))},
        "dream": {"per_seed": dream, **mean_se(dream), "dream_objective": [ctrls[f"dream_s{s}"]["dream"]["objective"] for s in SEEDS]},
        "world_model_gap": {"per_seed": gaps, **gap_ms, "zero_within_2se": bool(abs(gap_ms["mean"]) <= 2 * gap_ms["se"])},
        "optimiser_gap": mean_se([c - opt for c in c_real]),
        "v1_gap": {"per_seed": v1_gaps, **v1["seed_study"]["summary"][V1_GAP]},
        "tests": tests, "coverage": cov,
        "coverage_cells": {"t": "t_left_frac (one cell per step)", "x_bin": X_BIN, "min_rows": MIN_CELL_ROWS},
        "controllers": {k: {kk: v[kk] for kk in ("theta", "holdings", "max_trade_pct", "real", "dream", "seconds", "final_best_fitness",
                                                   "holdings_all_paths_identical") if kk in v} for k, v in ctrls.items()},
    }


# ---- markdown ------------------------------------------------------------------------------------
def f0(v: float) -> str:
    return f"{v:,.0f}"


def pm(d: dict) -> str:
    return f"{d['mean']:,.0f} ± {d['se']:,.0f}"


def write_markdown(R: dict) -> None:
    g, tests, b = R["world_model_gap"], {t["test"]: t for t in R["tests"]}, R["bench"]
    vs_plug = tests["dream - plug-in AC (real objective)"]
    vs_v1 = tests["v2 gap - v1 epistemic T=1.0 gap"]
    cr_plug = tests["C_real - plug-in AC (real objective)"]
    worse = lambda t: "worse than" if t["diff"] > 0 else "better than"
    sig = lambda t: "significant at 2 SE" if t["significant_2se"] else "not significant at 2 SE"
    L = ["# v2 results", "",
         "## Success criteria", "",
         "- **(a)** The dream controller's world_model gap (real objective of the epistemic T=1.0, beta=0 dream controller "
         "minus that of C_real, paired by seed) is indistinguishable from 0 at 2 SE: |mean| <= 2 SE over seeds 0-4.",
         "- **(b)** How the dream controller compares with plug-in AC (`evaluate.plugin_ac` on the same buffer), on the same "
         "20,000 CRN TrueMarket paths, paired by seed.", "",
         "## Verdict", "",
         f"- **(a) {'Met' if g['zero_within_2se'] else 'Not met'}.** world_model gap = {pm(g)} "
         f"(2 SE = {2 * g['se']:,.0f}; n = {g['n']} seeds). v1 epistemic T=1.0 gap was {pm(R['v1_gap'])}; "
         f"paired difference v2 - v1 = {vs_v1['diff']:,.0f} ± {vs_v1['se']:,.0f} ({sig(vs_v1)}).",
         f"- **(b)** Dream controller {worse(vs_plug)} plug-in AC by {abs(vs_plug['diff']):,.0f} ± {vs_plug['se']:,.0f} "
         f"({sig(vs_plug)}). Dream {pm(R['dream'])} vs plug-in AC {f0(b['plugin_ac']['objective'])} "
         f"(AC optimum {f0(b['ac']['objective'])}).",
         f"- C_real is {worse(cr_plug)} plug-in AC by {abs(cr_plug['diff']):,.0f} ± {cr_plug['se']:,.0f} ({sig(cr_plug)}).", "",
         "With 5 seeds a 2-SE test only detects gaps of roughly 2-3x the seed SE, so 'indistinguishable' bounds the gap "
         f"(here |gap| <~ {abs(g['mean']) + 2 * g['se']:,.0f}) rather than proving it is 0.", ""]

    L += ["## 1. World model: Ensemble(K=5) on all rows of data/buffer.parquet", "",
          f"Buffer: {R['buffer']['rows']:,} rows, {R['buffer']['episodes']:,} episodes ({R['buffer']['done_rows']:,} `done` rows). "
          "gamma and eta are `run_experiment.impact_slopes` 0-10% of X slopes at the episode start; sigma is "
          "`run_experiment.learned_sigma` (mean predicted std of dS, aleatoric + epistemic) over the fitted rows. "
          f"Bootstrap SE: {R['learned']['gamma']['n_boot']} refits of the seed-0 Ensemble on episode-resampled buffers (as v1). "
          "v1 sigma had no bootstrap SE.", "",
          "| | truth | v2 seed 0 ± boot SE (ratio) | v2 seeds 0-4 mean ± SE | v1 M_main (38k done=False rows) | v1 M_all (40k rows) |",
          "|---|---|---|---|---|---|"]
    for k in ("gamma", "eta", "sigma"):
        l, v1m, v1a = R["learned"][k], R["v1_learned"]["m_main"], R["v1_learned"]["m_all"]
        v1s = lambda d: f"{d[k]:.3e}" + (f" ± {d[k + '_se']:.1e}" if d[k + "_se"] is not None else "") + f" ({d[k] / l['truth']:.2f})"
        L.append(f"| {k} | {l['truth']:.3e} | {l['seed0']:.3e} ± {l['bootstrap_se']:.1e} ({l['seed0'] / l['truth']:.3f}) | "
                 f"{l['across_seeds']['mean']:.3e} ± {l['across_seeds']['se']:.1e} | {v1s(v1m)} | {v1s(v1a)} |")
    pe, ps = R["plugin_ac"]["estimates"], R["plugin_ac"]["se"]
    L += ["", f"Plug-in AC (OLS on the same {R['plugin_ac']['n_rows']:,} rows): gamma {pe['gamma']:.3e} ± {ps['gamma']:.1e}, "
          f"eta {pe['eta']:.3e} ± {ps['eta']:.1e}, sigma {pe['sigma']:.4f} ± {ps['sigma']:.1e}.", "",
          "`evaluate.plugin_ac` requires each episode's `step` to run 1..k, which mid-day episodes (first step "
          "N - steps_left + 1) violate, so it is given the buffer with `step` renumbered 1..k within each episode. Its "
          "regressions only use `step` for ordering and the contiguity check, and every episode starts at S0, so the "
          "estimates are those of the original rows.", ""]

    L += ["## 2-4. Controllers on the 20,000 CRN TrueMarket paths (seed 1)", "",
          f"Dream controller: `DreamMarket(Ensemble_s, T=1.0, mode=\"epistemic\")`, beta = 0. C_real: TrueMarket. Both trained by "
          f"`train.train` with C_real's CMA-ES settings ({R['generations']} generations, popsize 64, 16 rollouts, sigma0 0.5, "
          "decay 0.98) on the batched markets; seed s is both the world-model and the CMA-ES seed. Static schedules are "
          "scored with `evaluate.benchmarks` on the same paths.", "",
          "| policy | real objective (mean ± SE over seeds) | world_model gap | gap to AC optimum |", "|---|---|---|---|"]
    for name, key in (("AC optimum", "ac"), ("TWAP", "twap"), ("plug-in AC (buffer)", "plugin_ac")):
        L.append(f"| {name} | {f0(b[key]['objective'])} | | {b[key]['objective'] - b['ac']['objective']:,.1f} |")
    L.append(f"| C_real | {pm(R['c_real'])} | | {pm(R['optimiser_gap'])} |")
    L.append(f"| dream (epistemic T=1.0) | {pm(R['dream'])} | {pm(g)} | "
             f"{pm(mean_se(np.subtract(R['dream']['per_seed'], b['ac']['objective'])))} |")
    L += ["", "| seed | C_real | dream | world_model gap | v1 gap | dream objective in the dream |", "|---|---|---|---|---|---|"]
    for i, s in enumerate(R["seeds"]):
        L.append(f"| {s} | {f0(R['c_real']['per_seed'][i])} | {f0(R['dream']['per_seed'][i])} | {f0(g['per_seed'][i])} | "
                 f"{f0(R['v1_gap']['per_seed'][i])} | {f0(R['dream']['dream_objective'][i])} |")
    L += ["", f"C_real reproduces v1's seed-study C_real exactly: {R['c_real']['matches_v1']}.", ""]

    L += ["## 5. Paired 2-SE tests (paired by seed, n = 5)", "", "| test | diff | SE | per seed | significant at 2 SE |", "|---|---|---|---|---|"]
    for t in R["tests"]:
        L.append(f"| {t['test']} | {t['diff']:,.0f} | {t['se']:,.0f} | {', '.join(f0(v) for v in t['per_seed'])} | "
                 f"{'yes' if t['significant_2se'] else 'no'} |")
    L += ["", "Plug-in AC does not depend on the seed, so its comparisons carry only the controllers' seed-to-seed spread.", ""]

    c = R["coverage"]
    L += ["## 6. Coverage", "",
          f"Cell = one `t_left_frac` value (one step) x one `x_left_frac` bin of width {X_BIN}. Share = fraction of the "
          f"pre-trade states visited on the 20,000 CRN paths that lie in a buffer cell with >= {MIN_CELL_ROWS} rows. The "
          "controllers ignore `last_return` and holdings do not depend on prices, so every path visits the same 20 states.", "",
          "| policy | share | fewest buffer rows in a visited cell | steps in thin cells |", "|---|---|---|---|"]
    for name, v in c.items():
        L.append(f"| {name} | {100 * v['share']:.0f}% | {v['min_cell_rows']:,} | {', '.join(map(str, v['thin_steps'])) or '-'} |")

    L += ["", "## 7. Holdings", "", "![holdings](holdings.png)", "", "![C_real holdings](holdings_c_real.png)", ""]
    (OUT / "results.md").write_text("\n".join(L))


def plots(R: dict) -> None:
    H = lambda n: np.asarray(R["controllers"][n]["holdings"])
    plot_holdings({**{f"dream s{s}": H(f"dream_s{s}") for s in SEEDS}, "C_real s0": H("c_real_s0"),
                   "plug-in AC": np.asarray(R["plugin_ac"]["holdings"])}, P, path=OUT / "holdings.png")
    plot_holdings({**{f"C_real s{s}": H(f"c_real_s{s}") for s in SEEDS}, "plug-in AC": np.asarray(R["plugin_ac"]["holdings"])},
                  P, path=OUT / "holdings_c_real.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--out", default=str(OUT), help="output dir (change only for smoke tests)")
    ap.add_argument("--report-only", action="store_true", help="rebuild results.md and plots from results.json")
    args = ap.parse_args()
    set_out(args.out)
    if args.report_only:
        R = json.loads((OUT / "results.json").read_text())
        plots(R)
        write_markdown(R)
        return
    torch.set_num_threads(1)
    for d in (OUT, MODELS, CTRLS):
        d.mkdir(parents=True, exist_ok=True)
    G, t0 = args.generations, time.time()
    buf = pd.read_parquet(BUFFER)
    renumbered = buf.copy()
    renumbered["step"] = (renumbered.groupby("episode_id").cumcount() + 1).astype("int32")
    bench = benchmarks(P, seed=EVAL_TRUE, n_paths=N_EVAL, buffer=renumbered)
    plug = plugin_ac(renumbered, P)
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        real_futs = {f"c_real_s{s}": pool.submit(ctrl_job, c_real_spec(s, G), str(OUT)) for s in SEEDS}
        fit_futs = [pool.submit(fit_job, s, str(OUT)) for s in SEEDS]
        boot_futs = [pool.submit(boot_job, j) for j in range(args.n_boot)]
        fits = [f.result() for f in fit_futs]
        print(f"[fits] {[(f['gamma'], f['eta'], f['sigma']) for f in fits]}", flush=True)
        dream_futs = {f"dream_s{s}": pool.submit(ctrl_job, dream_spec(s, G, fits[i]), str(OUT)) for i, s in enumerate(SEEDS)}
        ctrls = {k: f.result() for k, f in (real_futs | dream_futs).items()}
        boots = [f.result() for f in boot_futs]
    R = compute(fits, boots, ctrls, bench, plug, buf, G)
    R["wall_seconds"] = time.time() - t0
    R = json.loads(json.dumps(R, default=float))
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    plots(R)
    write_markdown(R)
    print(f"done in {R['wall_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
