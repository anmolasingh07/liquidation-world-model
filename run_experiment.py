"""Phase 2 experiment: world model, dream controllers, ensemble penalty, iterative loop, M_all bonus.

Uses only the repo modules (collect, world_model, train, controller, evaluate, plots).
Writes everything to results/ and a summary to results/results.md.

    .venv/bin/python run_experiment.py [--workers 10] [--generations 300]

Every controller (C_real included) is trained by train.train on the batched markets (BatchTrueMarket /
BatchDreamMarket, popsize x rollouts = 1024 episodes per step); independent runs go to parallel worker
processes. CMA-ES runs are cached in results/controllers/<name>.json, so an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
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
from collect import append_episodes
from controller import Controller, ControllerBatch
from evaluate import StaticSchedule, batch_evaluate, decompose, evaluate, rollout
from market import MarketParams, TrueMarket
from plots import impact_curves, plot_holdings, plot_impact_curve
from train import train
from world_model import BatchDreamMarket, DreamMarket, Ensemble

# ---- fixed seeds ---------------------------------------------------------------------------------
SEEDS = {
    "world_model": 0,  # Ensemble(K=5, seed=...) for M_main, every iterative retrain and M_all
    "train": 0,  # train(..., seed=...) for every controller, identical to C_real in train.py
    "eval_true": 1,  # TrueMarket seed for the 20,000 CRN scoring paths (train.py main uses seed + 1)
    "eval_dream": 2,  # DreamMarket seed for dream objectives
    "holdings_plot": 1,  # TrueMarket seed for plotted rollouts (controllers ignore last_return anyway)
    "iter_collect": [101, 102, 103],  # TrueMarket seeds for append_episodes in iterative rounds 1..3
}
K = 5
TEMPERATURES = [0.1, 0.5, 1.0, 1.5]
BETAS = [0.0, 0.5, 2.0]
N_EVAL = 20_000
N_ITER_EPISODES = 500
N_ROUNDS = 3

P = MarketParams()
BUFFER = Path("data/buffer.parquet")
OUT = Path("results")
MODELS = OUT / "models"
CTRLS = OUT / "controllers"
ITER_BUFFER = OUT / "buffer_iter.parquet"


# ---- ensemble-disagreement penalty ---------------------------------------------------------------
class PenalisedDreamMarket:
    """DreamMarket whose episode cost adds beta * sum_k (n_k * d_fill_k + x_k * d_dS_k).

    d = Ensemble.disagreement(obs_before_step, n_k) in $/share. n_k * d_fill is the $ spread of the
    step's proceeds across members; x_k * d_dS the $ spread of the price move on the shares still held.
    Minimising cost + penalty == maximising reward - beta * disagreement. beta = 0 is exactly DreamMarket.
    """

    def __init__(self, ensemble: Ensemble, temperature: float, beta: float, seed: int = 0):
        self.ensemble = ensemble
        self.beta = beta
        self.inner = DreamMarket(ensemble, temperature, seed=seed)
        self.params = self.inner.params

    def reset(self) -> np.ndarray:
        self.obs = self.inner.reset()
        self.penalty = 0.0
        return self.obs

    def step(self, n_shares: float):
        before = self.obs
        self.obs, fill, done, info = self.inner.step(n_shares)
        if self.beta:
            d = self.ensemble.disagreement(before, info["n_shares"])
            self.penalty += self.beta * (info["n_shares"] * d[1] + self.inner.x * d[0])
        if done:
            info = {**info, "cost": info["cost"] + self.penalty, "penalty": self.penalty}
        return self.obs, fill, done, info

    def batch(self, n_copies: int, n_rollouts: int) -> BatchPenalisedDreamMarket:
        return BatchPenalisedDreamMarket(self.ensemble, self.inner.temperature, self.beta, self.inner.seed, n_rollouts, n_copies)


class BatchPenalisedDreamMarket:
    """Vectorised PenalisedDreamMarket on top of BatchDreamMarket (disagreement from one stacked forward pass)."""

    def __init__(self, ensemble: Ensemble, temperature: float, beta: float, seed: int = 0, n_rollouts: int = 1, n_copies: int = 1):
        self.ensemble = ensemble
        self.beta = beta
        self.inner = BatchDreamMarket(ensemble, temperature, seed=seed, n_rollouts=n_rollouts, n_copies=n_copies)
        self.params = self.inner.params

    def reset(self) -> np.ndarray:
        self.obs = self.inner.reset()
        self.penalty = np.zeros(self.inner.B)
        return self.obs

    def step(self, n_shares: np.ndarray):
        before = self.obs
        self.obs, fill, done, info = self.inner.step(n_shares)
        if self.beta:
            d = self.ensemble.disagreement_batch(before, info["n_shares"])
            self.penalty = self.penalty + self.beta * (info["n_shares"] * d[:, 1] + self.inner.x * d[:, 0])
        if done:
            info = {**info, "cost": info["cost"] + self.penalty, "penalty": self.penalty}
        return self.obs, fill, done, info


# ---- helpers -------------------------------------------------------------------------------------
def fit_ensemble(df: pd.DataFrame, path: Path) -> Ensemble:
    ens = Ensemble(K=K, params=P, seed=SEEDS["world_model"]).fit(df)
    ens.save(path)
    return ens


def impact_slopes(model) -> dict:
    """Least-squares slopes through the origin of learned impact vs n over 0-50% and 0-10% of X."""
    c = impact_curves(model, P, max_frac=0.5, n_points=51)
    n = c["n_shares"]
    out = {}
    for tag, mask in (("0_50", n <= 0.5 * P.X + 1e-9), ("0_10", n <= 0.1 * P.X + 1e-9)):
        nn = n[mask]
        out[f"gamma_{tag}"] = float(nn @ c["permanent_learned"][mask] / (nn @ nn))
        out[f"eta_{tag}"] = float(nn @ c["temporary_learned"][mask] / (nn @ nn)) * P.tau
    return out


def true_factory():
    return TrueMarket(P, seed=SEEDS["eval_true"])


def max_trade_pct(holdings: np.ndarray) -> float:
    return float(100 * np.max(ac.trades(holdings)) / P.X)


# ---- worker: train one controller with train.train and score it --------------------------------
def run_job(spec: dict) -> dict:
    """spec: name, market ("true" | "dream"), model (path), temperature, beta, generations. Cache is reused only for an identical spec."""
    torch.set_num_threads(1)
    cache = Path(spec["cache_dir"]) / f"{spec['name']}.json"
    if cache.exists() and (cached := json.loads(cache.read_text()))["spec"] == spec:
        return cached
    t0 = time.time()
    if spec["market"] == "true":
        factory = lambda s: TrueMarket(P, seed=s)
    else:
        ens = Ensemble.load(spec["model"])
        beta = spec.get("beta", 0.0)
        factory = lambda s: PenalisedDreamMarket(ens, spec["temperature"], beta, seed=s)
    ctrl, history = train(factory, P, generations=spec["generations"], seed=SEEDS["train"])
    res = {"spec": spec, "theta": ctrl.theta.tolist(), "final_best_fitness": history[-1]}
    n_eval = spec["n_eval"]
    res["real"] = evaluate(ctrl, true_factory, n_eval)
    holdings = rollout(ctrl, TrueMarket(P, seed=SEEDS["holdings_plot"]))[0]
    res["holdings"] = holdings.tolist()
    res["max_trade_pct"] = max_trade_pct(holdings)
    if spec["market"] == "dream":
        one = ControllerBatch(ctrl.theta, n_eval, X=P.X)
        res["dream"] = batch_evaluate(one, DreamMarket(ens, spec["temperature"], seed=SEEDS["eval_dream"]).batch(1, n_eval))
        if spec.get("beta"):
            res["dream_penalised"] = batch_evaluate(
                one, PenalisedDreamMarket(ens, spec["temperature"], spec["beta"], seed=SEEDS["eval_dream"]).batch(1, n_eval)
            )
    res["seconds"] = time.time() - t0
    cache.write_text(json.dumps(res, indent=1))
    print(f"[done] {spec['name']}: real {res['real']['objective']:.1f} ({res['seconds']:.0f}s)", flush=True)
    return res


def ctrl_of(res: dict) -> Controller:
    return Controller.from_params(np.asarray(res["theta"]), X=P.X)


# ---- markdown ------------------------------------------------------------------------------------
def table(header: list[str], rows: list[list]) -> str:
    fmt = lambda v: f"{v:,.1f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def sci(v: float) -> str:
    return f"{v:.3e}"


def main() -> None:
    global OUT, MODELS, CTRLS, ITER_BUFFER, N_EVAL, N_ITER_EPISODES
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--out", default="results", help="output dir (change only for smoke tests)")
    ap.add_argument("--n-eval", type=int, default=N_EVAL)
    ap.add_argument("--iter-episodes", type=int, default=N_ITER_EPISODES)
    args = ap.parse_args()
    OUT = Path(args.out)
    MODELS, CTRLS, ITER_BUFFER = OUT / "models", OUT / "controllers", OUT / "buffer_iter.parquet"
    N_EVAL, N_ITER_EPISODES = args.n_eval, args.iter_episodes
    torch.set_num_threads(1)
    for d in (OUT, MODELS, CTRLS):
        d.mkdir(parents=True, exist_ok=True)
    G = args.generations
    t_start = time.time()
    R: dict = {"seeds": SEEDS, "generations": G, "n_eval": N_EVAL, "K": K, "n_iter_episodes": N_ITER_EPISODES}

    # Benchmarks on the shared CRN paths.
    bench = {name: StaticSchedule(P, h) for name, h in (("twap", ac.twap_holdings(P)), ("ac", ac.optimal_holdings(P)))}
    R["bench"] = {name: evaluate(pol, true_factory, N_EVAL) for name, pol in bench.items()}
    R["bench"]["twap"]["analytic"] = ac.objective(P, ac.twap_holdings(P))
    R["bench"]["ac"]["analytic"] = ac.objective(P, ac.optimal_holdings(P))
    R["bench"]["twap"]["max_trade_pct"] = max_trade_pct(ac.twap_holdings(P))
    R["bench"]["ac"]["max_trade_pct"] = max_trade_pct(ac.optimal_holdings(P))
    opt = R["bench"]["ac"]

    # Step 1: M_main on done == False rows.
    buf = pd.read_parquet(BUFFER)
    m_main = fit_ensemble(buf[~buf["done"]], MODELS / "m_main.pt")
    R["step1"] = {"rows": int((~buf["done"]).sum()), "slopes": impact_slopes(m_main)}
    plot_impact_curve(m_main, P, max_frac=0.5, path=OUT / "step1_impact_m_main.png")
    print(f"[step1] {R['step1']}", flush=True)

    # Step 6 model: M_all on every row.
    m_all = fit_ensemble(buf, MODELS / "m_all.pt")
    R["step6"] = {"rows": len(buf), "slopes": impact_slopes(m_all)}
    plot_impact_curve(m_all, P, max_frac=0.5, path=OUT / "step6_impact_m_all.png")

    dream = lambda name, model, temp, beta=0.0: {
        "name": name, "market": "dream", "model": str(model), "temperature": temp, "beta": beta, "generations": G,
        "model_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        "cache_dir": str(CTRLS), "n_eval": N_EVAL,
    }
    jobs = {"c_real": {"name": "c_real", "market": "true", "generations": G, "cache_dir": str(CTRLS), "n_eval": N_EVAL}}
    jobs |= {f"dream_T{t}": dream(f"dream_T{t}", MODELS / "m_main.pt", t) for t in TEMPERATURES}
    jobs |= {f"pen_beta{b}": dream(f"pen_beta{b}", MODELS / "m_main.pt", 1.0, b) for b in BETAS}
    jobs["m_all_T1.0"] = dream("m_all_T1.0", MODELS / "m_all.pt", 1.0)

    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futs = {k: pool.submit(run_job, s) for k, s in jobs.items()}
        res = {k: futs[k].result() for k in ["c_real", *[f"dream_T{t}" for t in TEMPERATURES]]}
        c_real = res["c_real"]["real"]

        # Step 5: iterative loop (starts as soon as step 2 is done; runs alongside steps 4 and 6).
        shutil.copyfile(BUFFER, ITER_BUFFER)
        pool_best = {f"dream_T{t}": res[f"dream_T{t}"] for t in TEMPERATURES}
        R["step5"] = []
        for k in range(1, N_ROUNDS + 1):
            best_name = min(pool_best, key=lambda n: pool_best[n]["real"]["objective"])
            new = append_episodes(
                ctrl_of(pool_best[best_name]), N_ITER_EPISODES, f"iter_{k}", ITER_BUFFER, P, seed=SEEDS["iter_collect"][k - 1]
            )
            df = pd.read_parquet(ITER_BUFFER)
            model_path = MODELS / f"m_iter{k}.pt"
            m_k = fit_ensemble(df[~df["done"]], model_path)
            r = pool.submit(run_job, dream(f"iter{k}_T1.0", model_path, 1.0)).result()
            pool_best[f"iter{k}_T1.0"] = r
            res[f"iter{k}_T1.0"] = r
            R["step5"].append({
                "round": k, "collector": best_name, "new_rows": len(new), "rows_done_false": int((~df["done"]).sum()),
                "slopes": impact_slopes(m_k), "name": f"iter{k}_T1.0",
            })
            print(f"[step5] round {k}: real {r['real']['objective']:.1f}", flush=True)
        res |= {k: futs[k].result() for k in futs if k not in res}

    # ---- assemble ------------------------------------------------------------------------------
    def row(name: str) -> dict:
        r = res[name]
        out = {"dream": r.get("dream", {}).get("objective"), "real": r["real"]["objective"],
               "max_trade_pct": r["max_trade_pct"], **decompose(r["real"], c_real, opt)}
        if "dream_penalised" in r:
            out["dream_penalised"] = r["dream_penalised"]["objective"]
        return out

    R["c_real"] = {**res["c_real"]["real"], "max_trade_pct": res["c_real"]["max_trade_pct"]}
    R["step2"] = {t: row(f"dream_T{t}") for t in TEMPERATURES}
    R["step4"] = {b: row(f"pen_beta{b}") for b in BETAS}
    for e in R["step5"]:
        e |= row(e["name"])
    R["step6"] |= {"m_all": row("m_all_T1.0"), "m_main": row("dream_T1.0")}
    R["controllers"] = {k: {kk: v[kk] for kk in ("theta", "holdings", "seconds", "final_best_fitness") if kk in v}
                        for k, v in res.items()}
    R["wall_seconds"] = time.time() - t_start
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))

    # ---- plots ---------------------------------------------------------------------------------
    H = lambda n: np.asarray(res[n]["holdings"])
    plot_holdings({"C_real": H("c_real"), "TWAP": ac.twap_holdings(P), **{f"dream T={t}": H(f"dream_T{t}") for t in TEMPERATURES}},
                  P, path=OUT / "step2_holdings.png")
    plot_holdings({"C_real": H("c_real"), **{f"T=1.0, beta={b}": H(f"pen_beta{b}") for b in BETAS}}, P,
                  path=OUT / "step4_holdings.png")
    plot_holdings({"C_real": H("c_real"), "round 0 (T=1.0)": H("dream_T1.0"),
                   **{f"round {k}": H(f"iter{k}_T1.0") for k in range(1, N_ROUNDS + 1)}}, P, path=OUT / "step5_holdings.png")
    plot_holdings({"C_real": H("c_real"), "M_main T=1.0": H("dream_T1.0"), "M_all T=1.0": H("m_all_T1.0")}, P,
                  path=OUT / "step6_holdings.png")

    write_markdown(R)
    print(f"done in {R['wall_seconds'] / 60:.1f} min", flush=True)


def write_markdown(R: dict) -> None:
    b, s1 = R["bench"], R["step1"]["slopes"]
    md = [
        "# Phase 2 results",
        "",
        f"Generated by `run_experiment.py`. Seeds: `{json.dumps(R['seeds'])}`. Ensembles: K={R['K']}, default "
        f"WorldModel settings. Controllers: `train.train` defaults ({R['generations']} generations, popsize 64, "
        f"16 rollouts, sigma0 0.5, sigma decay 0.98/gen, mean of CMA-ES means over the 2nd half, seed {R['seeds']['train']}), "
        "all trained on the batched markets (C_real included). "
        f"Every real objective is `evaluate.evaluate` on the same {R['n_eval']:,} TrueMarket paths "
        f"(seed {R['seeds']['eval_true']}); dream objectives use the batched DreamMarket seed {R['seeds']['eval_dream']}, {R['n_eval']:,} paths. "
        "Objective = mean(IS) + lam * var(IS), in $. Gap columns are `decompose(c_dream, c_real, optimum)` "
        "with the evaluated AC objective as optimum. Max trade = largest single-step trade (incl. the forced "
        "final sale) on a TrueMarket rollout, % of X.",
        "",
        "## Benchmarks",
        "",
        table(["policy", "real objective", "analytic objective", "max trade %X"], [
            ["AC optimum", b["ac"]["objective"], b["ac"]["analytic"], round(b["ac"]["max_trade_pct"], 2)],
            ["TWAP", b["twap"]["objective"], b["twap"]["analytic"], round(b["twap"]["max_trade_pct"], 2)],
            ["C_real (TrueMarket)", R["c_real"]["objective"], "", round(R["c_real"]["max_trade_pct"], 2)],
        ]),
        "",
        "## Step 1: world model M_main (done == False rows)",
        "",
        f"{R['step1']['rows']:,} training rows. Slopes are least-squares fits through the origin of the learned "
        "impact curve at the episode start (obs = [1, 1, 0], S_prev = S0). The buffer's random policy never "
        "trades more than 10% of X, so 0-10% is in support and 10-50% is extrapolation.",
        "",
        table(["parameter", "truth", "learned (0-50% X)", "ratio", "learned (0-10% X)", "ratio"], [
            ["gamma (permanent)", sci(P.gamma), sci(s1["gamma_0_50"]), f"{s1['gamma_0_50'] / P.gamma:.3f}",
             sci(s1["gamma_0_10"]), f"{s1['gamma_0_10'] / P.gamma:.3f}"],
            ["eta (temporary)", sci(P.eta), sci(s1["eta_0_50"]), f"{s1['eta_0_50'] / P.eta:.3f}",
             sci(s1["eta_0_10"]), f"{s1['eta_0_10'] / P.eta:.3f}"],
        ]),
        "",
        "![impact](step1_impact_m_main.png)",
        "",
        "## Steps 2-3: dream controllers in DreamMarket(M_main, temperature), scored on TrueMarket",
        "",
    ]
    gap_hdr = ["dream objective", "real objective", "total gap", "world_model gap", "optimiser gap", "max trade %X"]
    gap = lambda r: [r["dream"], r["real"], r["total"], r["world_model"], r["optimiser"], round(r["max_trade_pct"], 2)]
    md += [table(["temperature", *gap_hdr], [[t, *gap(r)] for t, r in R["step2"].items()]), "", "![holdings](step2_holdings.png)", ""]
    md += [
        "## Step 4: ensemble-disagreement penalty (temperature 1.0)",
        "",
        "Cost in the dream = IS + beta * sum_k (n_k * d_fill_k + x_k * d_dS_k), where d = `Ensemble.disagreement` "
        "($/share) at the pre-step obs and executed trade. Dream objective is unpenalised; the penalised one is "
        "what CMA-ES minimised.",
        "",
        table(["beta", "penalised dream objective", *gap_hdr],
              [[bb, r.get("dream_penalised", r["dream"]), *gap(r)] for bb, r in R["step4"].items()]),
        "",
        "![holdings](step4_holdings.png)",
        "",
        "## Step 5: iterative loop (temperature 1.0)",
        "",
        f"Each round appends {R['n_iter_episodes']} TrueMarket episodes from the best dream controller so far (lowest real "
        "objective among the step-2 controllers and earlier rounds) to a copy of the buffer "
        "(`results/buffer_iter.parquet`; `data/buffer.parquet` is untouched), refits M_main on done == False rows, and "
        "retrains the temperature-1.0 controller. Round 0 is the step-2 temperature-1.0 controller.",
        "",
        table(["round", "collector", "rows (done==False)", "gamma 0-50% / truth", "eta 0-50% / truth", *gap_hdr],
              [[0, "random", R["step1"]["rows"], f"{s1['gamma_0_50'] / P.gamma:.3f}", f"{s1['eta_0_50'] / P.eta:.3f}",
                *gap(R["step2"][1.0])]]
              + [[e["round"], e["collector"], e["rows_done_false"], f"{e['slopes']['gamma_0_50'] / P.gamma:.3f}",
                  f"{e['slopes']['eta_0_50'] / P.eta:.3f}", *gap(e)] for e in R["step5"]]),
        "",
        "![holdings](step5_holdings.png)",
        "",
        "## Step 6 (bonus): M_all, trained on all rows including done == True",
        "",
    ]
    s6 = R["step6"]
    sl = lambda s: [f"{s['gamma_0_50'] / P.gamma:.3f}", f"{s['eta_0_50'] / P.eta:.3f}"]
    md += [
        table(["model", "rows", "gamma 0-50% / truth", "eta 0-50% / truth", *gap_hdr], [
            ["M_main", R["step1"]["rows"], *sl(s1), *gap(s6["m_main"])],
            ["M_all", s6["rows"], *sl(s6["slopes"]), *gap(s6["m_all"])],
        ]),
        "",
        "![impact](step6_impact_m_all.png)",
        "",
        "![holdings](step6_holdings.png)",
        "",
        f"Total wall time: {R['wall_seconds'] / 60:.0f} min.",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(md))


if __name__ == "__main__":
    main()
