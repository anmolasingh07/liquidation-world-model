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
from world_model import OBS_COLS, BatchDreamMarket, DreamMarket, Ensemble

# ---- fixed seeds ---------------------------------------------------------------------------------
SEEDS = {
    "world_model": 0,  # Ensemble(K=5, seed=...) for M_main, every iterative retrain and M_all
    "train": 0,  # train(..., seed=...) for every controller, identical to C_real in train.py
    "eval_true": 1,  # TrueMarket seed for the 20,000 CRN scoring paths (train.py main uses seed + 1)
    "eval_dream": 2,  # DreamMarket seed for dream objectives
    "holdings_plot": 1,  # TrueMarket seed for plotted rollouts (controllers ignore last_return anyway)
    "iter_collect": [101, 102, 103],  # TrueMarket seeds for append_episodes in iterative rounds 1..3
    "iter_explore": [201, 202, 203],  # exploration-noise seeds of the collector in rounds 1..3
    "bootstrap": 3,  # episode resampling for the bootstrap standard errors of the learned slopes
    "scatter": 4,  # row sample of the buffer saved as plot data
}
N_SCATTER = 2000
K = 5
TEMPERATURES = [0.1, 0.5, 1.0, 1.5]
BETAS = [0.0, 0.5, 2.0]
N_EVAL = 20_000
N_ITER_EPISODES = 500
N_ROUNDS = 3
N_BOOT = 30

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

    def __init__(self, ensemble: Ensemble, temperature: float, beta: float, seed: int = 0, mode: str = "variance"):
        self.ensemble = ensemble
        self.beta = beta
        self.inner = DreamMarket(ensemble, temperature, seed=seed, mode=mode)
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
        return BatchPenalisedDreamMarket(
            self.ensemble, self.inner.temperature, self.beta, self.inner.seed, n_rollouts, n_copies, self.inner.mode
        )


class BatchPenalisedDreamMarket:
    """Vectorised PenalisedDreamMarket on top of BatchDreamMarket (disagreement from one stacked forward pass)."""

    def __init__(self, ensemble: Ensemble, temperature: float, beta: float, seed: int = 0, n_rollouts: int = 1,
                 n_copies: int = 1, mode: str = "variance"):
        self.ensemble = ensemble
        self.beta = beta
        self.inner = BatchDreamMarket(ensemble, temperature, seed=seed, n_rollouts=n_rollouts, n_copies=n_copies, mode=mode)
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
class ExplorePolicy:
    """`policy`'s trade times uniform(0.5, 1.5) (own seeded RNG), capped at the remaining shares."""

    def __init__(self, policy, seed: int, X: float = P.X):
        self.policy, self.X = policy, X
        self.rng = np.random.default_rng(seed)

    def act(self, obs: np.ndarray) -> float:
        return float(min(self.policy.act(obs) * self.rng.uniform(0.5, 1.5), obs[1] * self.X))


# ---- diagnostics ---------------------------------------------------------------------------------
def learned_sigma(ens: Ensemble, df: pd.DataFrame) -> dict:
    """Mean predicted std of dS over the rows of `df` (sqrt(tau) = 1): mixture (aleatoric + epistemic) and aleatoric."""
    means, vars_ = ens.predict_members_stacked(df[OBS_COLS].to_numpy(), df["n_shares"].to_numpy(), np.full(len(df), P.S0))
    return {"total": float(np.sqrt(vars_[..., 0].mean(0) + means[..., 0].var(0)).mean()),
            "aleatoric": float(np.sqrt(vars_[..., 0].mean(0)).mean())}


def boot_slopes(args: tuple[pd.DataFrame, int]) -> dict:
    """Impact slopes of an Ensemble fit on bootstrap replicate `j` (episodes resampled with replacement)."""
    torch.set_num_threads(1)
    df, j = args
    rows_by_episode = df.groupby("episode_id").indices
    episodes = np.array(list(rows_by_episode))
    boot = np.random.default_rng([SEEDS["bootstrap"], j]).choice(episodes, size=len(episodes), replace=True)
    rows = [rows_by_episode[e] for e in boot]
    part = df.iloc[np.concatenate(rows)].copy()
    part["episode_id"] = np.repeat(np.arange(len(boot), dtype=np.int64), [len(r) for r in rows])
    return impact_slopes(Ensemble(K=K, params=P, seed=SEEDS["world_model"]).fit(part))


def boot_se(futs: list) -> dict:
    reps = [f.result() for f in futs]
    return {k: float(np.std([r[k] for r in reps], ddof=1)) for k in reps[0]}


def done_row_audit(buf: pd.DataFrame) -> dict:
    """Residuals of the recorded dS and fill_price against TrueMarket's formulas, by done flag."""
    df = buf.sort_values(["episode_id", "step"], kind="stable")
    S_prev = P.S0 + df.groupby("episode_id")["dS"].cumsum().to_numpy() - df["dS"].to_numpy()
    n, done = df["n_shares"].to_numpy(), df["done"].to_numpy()
    r_dS = df["dS"].to_numpy() + P.tau * P.gamma * n / P.tau  # = sigma * sqrt(tau) * xi
    r_fill = df["fill_price"].to_numpy() - (S_prev - P.eta * n / P.tau)  # = 0
    out = {}
    for tag, m in (("done_false", ~done), ("done_true", done)):
        out[tag] = {"rows": int(m.sum()), "dS_resid_mean": float(r_dS[m].mean()), "dS_resid_se": float(r_dS[m].std(ddof=1) / np.sqrt(m.sum())),
                    "dS_resid_std": float(r_dS[m].std(ddof=1)), "fill_resid_mean": float(r_fill[m].mean()),
                    "fill_resid_maxabs": float(np.abs(r_fill[m]).max()), "n_frac_mean": float(n[m].mean() / P.X),
                    "n_frac_max": float(n[m].max() / P.X)}
    out["done_true"]["n_equals_remaining"] = bool(np.allclose(n[done], df["x_left_frac"].to_numpy()[done] * P.X))
    return out


def risk_check(R: dict, buf: pd.DataFrame) -> dict:
    """Variance-mode T = 0.1 / 1.5 controllers re-scored in the T = 1.0 dream (true price-risk scale), plus how
    far into the back-loaded region the done == False buffer reaches."""
    ens, out = Ensemble.load(MODELS / "m_main.pt"), {}
    for T in TEMPERATURES[0], TEMPERATURES[-1]:
        theta = R["controllers"][f"dream_T{T}"]["theta"]
        r = batch_evaluate(ControllerBatch(np.asarray(theta), R["n_eval"], X=P.X),
                           DreamMarket(ens, 1.0, seed=SEEDS["eval_dream"]).batch(1, R["n_eval"]))
        h = np.asarray(R["controllers"][f"dream_T{T}"]["holdings"]) / P.X
        out[str(T)] = {"dream_T1_mean": r["mean"], "dream_T1_lamvar": P.lam * r["var"], "dream_T1_objective": r["objective"],
                       "holdings_frac_step10": float(h[10]), "holdings_frac_step14": float(h[14])}
    nt = buf[~buf["done"]]
    late = nt["t_left_frac"] <= 0.4 + 1e-9
    out["buffer"] = {"max_x_left_frac_t_left_le_0.4": float(nt.loc[late, "x_left_frac"].max()),
                     "rows_x_left_gt_0.8_t_left_le_0.4": int((late & (nt["x_left_frac"] > 0.8)).sum())}
    out["ac_holdings_frac_step10"] = float(ac.optimal_holdings(P)[10] / P.X)
    return out


def model_files(R: dict) -> dict:
    return {"m_main": "m_main", "m_all": "m_all", **{f"iter{e['round']}": f"m_iter{e['round']}" for e in R["step5"]}}


def model_hashes(R: dict) -> dict:
    return {k: hashlib.sha256((MODELS / f"{f}.pt").read_bytes()).hexdigest() for k, f in model_files(R).items()}


def plot_data(R: dict, buf: pd.DataFrame) -> dict:
    """The data behind every plot / table: buffer scatter sample, impact curves of every model, holdings curves."""
    df = buf.sort_values(["episode_id", "step"], kind="stable").reset_index(drop=True)
    S_prev = P.S0 + df.groupby("episode_id")["dS"].cumsum().to_numpy() - df["dS"].to_numpy()
    idx = np.sort(np.random.default_rng(SEEDS["scatter"]).choice(len(df), N_SCATTER, replace=False))
    s = df.iloc[idx]
    scatter = {"episode_id": s["episode_id"].tolist(), "step": s["step"].tolist(), "n_shares": s["n_shares"].tolist(),
               "n_frac": (s["n_shares"] / P.X).tolist(), "dS": s["dS"].tolist(),
               "fill_minus_mid": (s["fill_price"].to_numpy() - S_prev[idx]).tolist(), "done": s["done"].tolist(),
               "x_left_frac": s["x_left_frac"].tolist(), "t_left_frac": s["t_left_frac"].tolist()}
    names = model_files(R)
    curves = {k: {c: v.tolist() for c, v in impact_curves(Ensemble.load(MODELS / f"{f}.pt"), P, max_frac=0.5, n_points=51).items()}
              for k, f in names.items()}
    holdings = {"AC": ac.optimal_holdings(P).tolist(), "TWAP": ac.twap_holdings(P).tolist(),
                **{k: v["holdings"] for k, v in R["controllers"].items()}}
    return {"buffer_scatter": {"source": str(BUFFER), "seed": SEEDS["scatter"], "n": N_SCATTER, "rows": scatter},
            "impact_curves": curves, "model_sha256": model_hashes(R), "holdings": holdings, "t": (np.arange(P.N + 1) * P.tau).tolist()}


def fit_ensemble(df: pd.DataFrame, path: Path, seed: int | None = None) -> Ensemble:
    ens = Ensemble(K=K, params=P, seed=SEEDS["world_model"] if seed is None else seed).fit(df)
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
        mode = spec.get("mode", "variance")
        factory = lambda s: PenalisedDreamMarket(ens, spec["temperature"], beta, seed=s, mode=mode)
    ctrl, history = train(factory, P, generations=spec["generations"], seed=spec.get("train_seed", SEEDS["train"]))
    res = {"spec": spec, "theta": ctrl.theta.tolist(), "final_best_fitness": history[-1]}
    n_eval = spec["n_eval"]
    res["real"] = evaluate(ctrl, true_factory, n_eval)
    holdings = rollout(ctrl, TrueMarket(P, seed=SEEDS["holdings_plot"]))[0]
    res["holdings"] = holdings.tolist()
    res["max_trade_pct"] = max_trade_pct(holdings)
    if spec["market"] == "dream":
        one = ControllerBatch(ctrl.theta, n_eval, X=P.X)
        res["dream"] = batch_evaluate(one, DreamMarket(ens, spec["temperature"], seed=SEEDS["eval_dream"], mode=mode).batch(1, n_eval))
        if spec.get("beta"):
            res["dream_penalised"] = batch_evaluate(
                one, PenalisedDreamMarket(ens, spec["temperature"], spec["beta"], seed=SEEDS["eval_dream"], mode=mode).batch(1, n_eval)
            )
    res["seconds"] = time.time() - t0
    cache.write_text(json.dumps(res, indent=1))
    print(f"[done] {spec['name']}: real {res['real']['objective']:.1f} ({res['seconds']:.0f}s)", flush=True)
    return res


def ctrl_of(res: dict) -> Controller:
    return Controller.from_params(np.asarray(res["theta"]), X=P.X)


# ---- seed study: every listed comparison repeated with independent training seeds ----------------
STUDY_SEEDS = [0, 1, 2, 3, 4]
SEED_OFFSET = 1000  # chain s collects / explores with the step-5 seeds + SEED_OFFSET * s
STUDY = {  # config -> (model, temperature, beta, mode); every one is scored on the same CRN TrueMarket paths
    "variance_T0.1": ("m_main", 0.1, 0.0, "variance"), "variance_T1.0": ("m_main", 1.0, 0.0, "variance"),
    **{f"epistemic_T{t}": ("m_main", t, 0.0, "epistemic") for t in TEMPERATURES},
    "epistemic_T1.0_beta0.5": ("m_main", 1.0, 0.5, "epistemic"),
    "m_all_epistemic_T1.0": ("m_all", 1.0, 0.0, "epistemic"),
}
SEED0_NAMES = {"variance_T0.1": "dream_T0.1", "variance_T1.0": "dream_T1.0",
               **{f"epistemic_T{t}": f"epi_T{t}" for t in TEMPERATURES}}  # seed 0 reuses the main run's controllers


def study_dirs(s: int) -> tuple[Path, Path]:
    """(models, controllers) of seed `s`; seed 0 is the main run itself."""
    if s == 0:
        return MODELS, CTRLS
    d = OUT / "seeds" / f"s{s}"
    return d / "models", d / "controllers"


def dream_spec(name: str, model: Path, temp: float, beta: float, mode: str, generations: int, ctrls: Path,
               n_eval: int, train_seed: int = 0) -> dict:
    spec = {"name": name, "market": "dream", "model": str(model), "temperature": temp, "beta": beta, "mode": mode,
            "generations": generations, "model_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
            "cache_dir": str(ctrls), "n_eval": n_eval}
    return spec if train_seed == SEEDS["train"] else spec | {"train_seed": train_seed}


def fit_job(args: tuple[str, int, str]) -> str:
    torch.set_num_threads(1)
    which, s, path = args
    buf = pd.read_parquet(BUFFER)
    fit_ensemble(buf if which == "m_all" else buf[~buf["done"]], Path(path), seed=s)
    return path


def loop_chain(args: tuple[int, str, str, str, int, int, int]) -> list[dict]:
    """Seed `s`'s step-5 chain: round 0 = beta 0.5 (variance, T = 1) on M_main_s, then 3 explore/refit/retrain rounds."""
    torch.set_num_threads(1)
    s, models, ctrls, buffer, generations, n_eval, n_episodes = args
    models, ctrls = Path(models), Path(ctrls)
    spec = lambda name, model: dream_spec(name, model, 1.0, 0.5, "variance", generations, ctrls, n_eval, s)
    out = [run_job(spec("pen_beta0.5", models / "m_main.pt"))]
    shutil.copyfile(BUFFER, buffer)
    for k in range(1, N_ROUNDS + 1):
        explorer = ExplorePolicy(ctrl_of(out[-1]), SEEDS["iter_explore"][k - 1] + SEED_OFFSET * s)
        append_episodes(explorer, n_episodes, f"iter_{k}", buffer, P, seed=SEEDS["iter_collect"][k - 1] + SEED_OFFSET * s)
        df = pd.read_parquet(buffer)
        fit_ensemble(df[~df["done"]], models / f"m_iter{k}.pt", seed=s)
        out.append(run_job(spec(f"iter{k}_T1.0_beta0.5", models / f"m_iter{k}.pt")))
    return out


def mean_se(x) -> dict:
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "n": len(x)}


def seed_study(R: dict, workers: int) -> dict:
    """World_model gap (real(dream controller) - real(C_real), both of seed s) per config and seed, mean ± SE
    across seeds, and paired-by-seed differences flagged at 2 SE."""
    G, n_eval, n_ep = R["generations"], R["n_eval"], R["n_iter_episodes"]
    for s in STUDY_SEEDS[1:]:
        for d in study_dirs(s):
            d.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        fits = [pool.submit(fit_job, (w, s, str(study_dirs(s)[0] / f"{w}.pt")))
                for s in STUDY_SEEDS[1:] for w in ("m_main", "m_all")]
        [f.result() for f in fits]
        chains = {s: pool.submit(loop_chain, (s, str(study_dirs(s)[0]), str(study_dirs(s)[1]),
                                              str(OUT / "seeds" / f"s{s}" / "buffer_iter.parquet"), G, n_eval, n_ep))
                  for s in STUDY_SEEDS[1:]}
        jobs = {}
        for s in STUDY_SEEDS:
            models, ctrls = study_dirs(s)
            jobs[(s, "c_real")] = {"name": "c_real", "market": "true", "generations": G, "cache_dir": str(ctrls), "n_eval": n_eval}
            if s:
                jobs[(s, "c_real")]["train_seed"] = s
            for cfg, (m, t, b, mode) in STUDY.items():
                name = SEED0_NAMES.get(cfg, cfg) if s == 0 else cfg
                jobs[(s, cfg)] = dream_spec(name, models / f"{m}.pt", t, b, mode, G, ctrls, n_eval, s)
        futs = {k: pool.submit(run_job, spec) for k, spec in jobs.items()}
        res = {k: f.result() for k, f in futs.items()}
        loops = {s: f.result() for s, f in chains.items()}
    real = lambda r: r["real"]["objective"]
    gaps = {cfg: [real(res[(s, cfg)]) - real(res[(s, "c_real")]) for s in STUDY_SEEDS] for cfg in STUDY}
    seed0_loop = [R["step4"]["0.5"]["world_model"], *[e["b05"]["world_model"] for e in R["step5"]]]
    for k in range(N_ROUNDS + 1):
        gaps[f"loop_round{k}"] = [seed0_loop[k], *[real(loops[s][k]) - real(res[(s, "c_real")]) for s in STUDY_SEEDS[1:]]]
    pairs = [("variance_T0.1", "variance_T1.0"), ("variance_T0.1", "epistemic_T0.1"), ("variance_T1.0", "epistemic_T1.0"),
             *[(f"epistemic_T{a}", f"epistemic_T{b}") for i, a in enumerate(TEMPERATURES) for b in TEMPERATURES[i + 1:]],
             ("epistemic_T1.0", "epistemic_T1.0_beta0.5"), ("epistemic_T1.0", "m_all_epistemic_T1.0"),
             *[("loop_round0", f"loop_round{k}") for k in range(1, N_ROUNDS + 1)],
             *[(f"loop_round{k}", f"loop_round{k + 1}") for k in range(1, N_ROUNDS)]]
    comps = []
    for a, b in pairs:
        d = mean_se(np.subtract(gaps[b], gaps[a]))
        comps.append({"a": a, "b": b, "diff_b_minus_a": d["mean"], "se": d["se"], "significant_2se": abs(d["mean"]) > 2 * d["se"]})
    summary = {}
    for cfg, g in gaps.items():
        summary[cfg] = mean_se(g) | {"gt_zero_2se": bool(mean_se(g)["mean"] > 2 * mean_se(g)["se"])}
    return {"seeds": STUDY_SEEDS, "seed_offset_collect_explore": SEED_OFFSET, "gaps": gaps, "summary": summary,
            "comparisons": comps, "c_real": [real(res[(s, "c_real")]) for s in STUDY_SEEDS],
            "real": {cfg: [real(res[(s, cfg)]) for s in STUDY_SEEDS] for cfg in STUDY}}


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
    ap.add_argument("--seed-study", action="store_true", help="add the 5-seed study to an existing results.json")
    ap.add_argument("--report-only", action="store_true", help="rebuild results.json plot data and results.md from results.json")
    args = ap.parse_args()
    OUT = Path(args.out)
    MODELS, CTRLS, ITER_BUFFER = OUT / "models", OUT / "controllers", OUT / "buffer_iter.parquet"
    if args.seed_study:
        R = json.loads((OUT / "results.json").read_text())
        t0 = time.time()
        R["seed_study"] = seed_study(R, args.workers)
        R["seed_study"]["wall_seconds"] = time.time() - t0
        (OUT / "results.json").write_text(json.dumps(R, indent=1))
        write_markdown(R)
        return
    if args.report_only:
        R = json.loads((OUT / "results.json").read_text())
        saved = R.get("plot_data", {}).get("model_sha256")
        if saved is not None and saved != model_hashes(R):
            raise SystemExit(f"{MODELS} no longer holds the models behind {OUT / 'results.json'}; rerun the experiment")
        buf = pd.read_parquet(BUFFER)
        R["risk_check"] = risk_check(R, buf)
        R["plot_data"] = plot_data(R, buf)
        (OUT / "results.json").write_text(json.dumps(R, indent=1))
        write_markdown(R)
        return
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

    # Step 1: M_main on done == False rows (+ audit of how the buffer records the forced final sale).
    buf = pd.read_parquet(BUFFER)
    R["done_audit"] = done_row_audit(buf)
    df_main = buf[~buf["done"]]
    m_main = fit_ensemble(df_main, MODELS / "m_main.pt")
    R["step1"] = {"rows": len(df_main), "slopes": impact_slopes(m_main), "sigma": learned_sigma(m_main, df_main)}
    plot_impact_curve(m_main, P, max_frac=0.5, path=OUT / "step1_impact_m_main.png")
    print(f"[step1] {R['step1']}", flush=True)

    # Step 6 model: M_all on every row.
    m_all = fit_ensemble(buf, MODELS / "m_all.pt")
    R["step6"] = {"rows": len(buf), "slopes": impact_slopes(m_all), "sigma": learned_sigma(m_all, buf)}
    plot_impact_curve(m_all, P, max_frac=0.5, path=OUT / "step6_impact_m_all.png")

    dream = lambda name, model, temp, beta=0.0, mode="variance": {
        "name": name, "market": "dream", "model": str(model), "temperature": temp, "beta": beta, "mode": mode,
        "generations": G, "model_sha256": hashlib.sha256(Path(model).read_bytes()).hexdigest(),
        "cache_dir": str(CTRLS), "n_eval": N_EVAL,
    }
    m_main_path = MODELS / "m_main.pt"
    jobs = {"pen_beta0.5": dream("pen_beta0.5", m_main_path, 1.0, 0.5)}  # first: it is the round-1 collector
    jobs["c_real"] = {"name": "c_real", "market": "true", "generations": G, "cache_dir": str(CTRLS), "n_eval": N_EVAL}
    jobs |= {f"dream_T{t}": dream(f"dream_T{t}", m_main_path, t) for t in TEMPERATURES}
    jobs |= {f"epi_T{t}": dream(f"epi_T{t}", m_main_path, t, mode="epistemic") for t in TEMPERATURES}
    jobs |= {f"pen_beta{b}": dream(f"pen_beta{b}", m_main_path, 1.0, b) for b in BETAS if b != 0.5}
    jobs["m_all_T1.0"] = dream("m_all_T1.0", MODELS / "m_all.pt", 1.0)

    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        futs = {k: pool.submit(run_job, s) for k, s in jobs.items()}
        boots = {name: [pool.submit(boot_slopes, (df, j)) for j in range(N_BOOT)] for name, df in (("m_main", df_main), ("m_all", buf))}

        # Step 5: iterative loop, collecting with the beta = 0.5 controller plus exploration noise.
        shutil.copyfile(BUFFER, ITER_BUFFER)
        res, collector_name = {}, "pen_beta0.5"
        res[collector_name] = futs[collector_name].result()
        R["step5"] = []
        for k in range(1, N_ROUNDS + 1):
            explorer = ExplorePolicy(ctrl_of(res[collector_name]), SEEDS["iter_explore"][k - 1])
            new = append_episodes(explorer, N_ITER_EPISODES, f"iter_{k}", ITER_BUFFER, P, seed=SEEDS["iter_collect"][k - 1])
            df = pd.read_parquet(ITER_BUFFER)
            df_k = df[~df["done"]]
            model_path = MODELS / f"m_iter{k}.pt"
            m_k = fit_ensemble(df_k, model_path)
            boots[f"iter{k}"] = [pool.submit(boot_slopes, (df_k, j)) for j in range(N_BOOT)]
            names = {"b0": f"iter{k}_T1.0", "b05": f"iter{k}_T1.0_beta0.5"}
            rf = {names["b0"]: pool.submit(run_job, dream(names["b0"], model_path, 1.0)),
                  names["b05"]: pool.submit(run_job, dream(names["b05"], model_path, 1.0, 0.5))}
            res |= {n: f.result() for n, f in rf.items()}
            R["step5"].append({
                "round": k, "collector": collector_name, "new_rows": len(new), "rows_done_false": len(df_k),
                "slopes": impact_slopes(m_k), "sigma": learned_sigma(m_k, df_k), "names": names,
            })
            collector_name = names["b05"]
            print(f"[step5] round {k}: real {res[names['b0']]['real']['objective']:.1f} / beta0.5 "
                  f"{res[names['b05']]['real']['objective']:.1f}", flush=True)
        res |= {k: futs[k].result() for k in futs if k not in res}
        R["boot_se"] = {name: boot_se(fs) for name, fs in boots.items()}
    c_real = res["c_real"]["real"]

    # ---- assemble ------------------------------------------------------------------------------
    def row(name: str) -> dict:
        r = res[name]
        out = {"dream": r.get("dream", {}).get("objective"), "real": r["real"]["objective"],
               "real_mean": r["real"]["mean"], "real_lamvar": P.lam * r["real"]["var"],
               "max_trade_pct": r["max_trade_pct"], **decompose(r["real"], c_real, opt)}
        if "dream" in r:
            out |= {"dream_mean": r["dream"]["mean"], "dream_lamvar": P.lam * r["dream"]["var"]}
        if "dream_penalised" in r:
            out["dream_penalised"] = r["dream_penalised"]["objective"]
        return out

    R["c_real"] = {**c_real, "max_trade_pct": res["c_real"]["max_trade_pct"]}
    R["step2"] = {t: row(f"dream_T{t}") for t in TEMPERATURES}
    R["step2_epistemic"] = {t: row(f"epi_T{t}") for t in TEMPERATURES}
    R["step4"] = {b: row(f"pen_beta{b}") for b in BETAS}
    for e in R["step5"]:
        e |= {"b0": row(e["names"]["b0"]), "b05": row(e["names"]["b05"])}
    R["step6"] |= {"m_all": row("m_all_T1.0"), "m_main": row("dream_T1.0")}
    R["controllers"] = {k: {kk: v[kk] for kk in ("theta", "holdings", "seconds", "final_best_fitness") if kk in v}
                        for k, v in res.items()}
    R["wall_seconds"] = time.time() - t_start
    R = json.loads(json.dumps(R, default=float))  # str keys, as when read back from results.json
    R["risk_check"] = risk_check(R, buf)
    R["plot_data"] = plot_data(R, buf)
    (OUT / "results.json").write_text(json.dumps(R, indent=1))

    # ---- plots ---------------------------------------------------------------------------------
    H = lambda n: np.asarray(res[n]["holdings"])
    plot_holdings({"C_real": H("c_real"), "TWAP": ac.twap_holdings(P), **{f"dream T={t}": H(f"dream_T{t}") for t in TEMPERATURES}},
                  P, path=OUT / "step2_holdings.png")
    plot_holdings({"TWAP": ac.twap_holdings(P), "dream T=0.1": H("dream_T0.1"), "dream T=1.5": H("dream_T1.5")},
                  P, path=OUT / "step3_holdings_T0.1_T1.5.png")
    plot_holdings({"C_real": H("c_real"), "TWAP": ac.twap_holdings(P), **{f"epistemic T={t}": H(f"epi_T{t}") for t in TEMPERATURES}},
                  P, path=OUT / "step2_epistemic_holdings.png")
    plot_holdings({"C_real": H("c_real"), **{f"T=1.0, beta={b}": H(f"pen_beta{b}") for b in BETAS}}, P,
                  path=OUT / "step4_holdings.png")
    plot_holdings({"C_real": H("c_real"), "round 0 (beta=0.5)": H("pen_beta0.5"),
                   **{f"round {e['round']} {tag}": H(e["names"][key]) for e in R["step5"]
                      for key, tag in (("b0", "beta=0"), ("b05", "beta=0.5"))}}, P, path=OUT / "step5_holdings.png")
    plot_holdings({"C_real": H("c_real"), "M_main T=1.0": H("dream_T1.0"), "M_all T=1.0": H("m_all_T1.0")}, P,
                  path=OUT / "step6_holdings.png")

    write_markdown(R)
    print(f"done in {R['wall_seconds'] / 60:.1f} min", flush=True)


def write_markdown(R: dict) -> None:
    b, s1, se = R["bench"], R["step1"]["slopes"], R["boot_se"]
    pm = lambda sl, e, key, truth: f"{sl[key]:.3e} ± {e[key]:.1e} ({sl[key] / truth:.2f})"
    models = [("M_main", R["step1"], se["m_main"])]
    models += [(f"round {e['round']}", e, se[f"iter{e['round']}"]) for e in R["step5"]]
    models += [("M_all (incl. done rows)", R["step6"], se["m_all"])]
    md = [
        "# Phase 2 results",
        "",
        f"Generated by `run_experiment.py`. Seeds: `{json.dumps(R['seeds'])}`. Ensembles: K={R['K']}, default "
        f"WorldModel settings. Controllers: `train.train` defaults ({R['generations']} generations, popsize 64, "
        f"16 rollouts, sigma0 0.5, sigma decay 0.98/gen, mean of CMA-ES means over the 2nd half, seed {R['seeds']['train']}), "
        "all trained on the batched markets (C_real included). "
        f"Every real objective is `evaluate.evaluate` on the same {R['n_eval']:,} TrueMarket paths "
        f"(seed {R['seeds']['eval_true']}); dream objectives use the batched DreamMarket (same mode and temperature "
        f"the controller was trained in) with seed {R['seeds']['eval_dream']}, {R['n_eval']:,} paths. "
        "Objective = E[IS] + lam * Var[IS], in $. Gap columns are `decompose(c_dream, c_real, optimum)` "
        "with the evaluated AC objective as optimum. Max trade = largest single-step trade (incl. the forced "
        "final sale) on a TrueMarket rollout, % of X.",
        "",
        "## Conclusions",
        "",
        *bottom_line(R),
        *conclusions(R),
        "",
        *seed_section(R),
        "## Benchmarks",
        "",
        table(["policy", "real objective", "E[IS]", "lam*Var[IS]", "analytic objective", "max trade %X"], [
            ["AC optimum", b["ac"]["objective"], b["ac"]["mean"], P.lam * b["ac"]["var"], b["ac"]["analytic"], round(b["ac"]["max_trade_pct"], 2)],
            ["TWAP", b["twap"]["objective"], b["twap"]["mean"], P.lam * b["twap"]["var"], b["twap"]["analytic"], round(b["twap"]["max_trade_pct"], 2)],
            ["C_real (TrueMarket)", R["c_real"]["objective"], R["c_real"]["mean"], P.lam * R["c_real"]["var"], "",
             round(R["c_real"]["max_trade_pct"], 2)],
        ]),
        "",
        "## Step 1: world model M_main (done == False rows), with diagnostics for every model",
        "",
        "Slopes are least-squares fits through the origin of the learned impact curve at the episode start "
        "(obs = [1, 1, 0], S_prev = S0), shown as learned ± bootstrap SE (learned / truth). SEs: std over "
        f"{N_BOOT} K={R['K']} ensembles refit on episode-bootstrap resamples of the same rows (seed "
        f"{R['seeds']['bootstrap']}). The random policy never trades more than 10% of X, so 0-10% is in support and "
        "10-50% is extrapolation. Learned sigma = mean over the model's training rows of the predicted std of dS "
        f"(tau = 1; truth {P.sigma}): total = mixture std (what a T=1 dream samples), aleatoric = mean member std.",
        "",
        table(["model", "rows", "sigma total", "sigma aleatoric", f"gamma 0-50% (truth {sci(P.gamma)})",
               f"eta 0-50% (truth {sci(P.eta)})", "gamma 0-10%", "eta 0-10%"],
              [[name, m["rows"] if "rows" in m else m["rows_done_false"], f"{m['sigma']['total']:.4f}",
                f"{m['sigma']['aleatoric']:.4f}", pm(m["slopes"], e, "gamma_0_50", P.gamma),
                pm(m["slopes"], e, "eta_0_50", P.eta), pm(m["slopes"], e, "gamma_0_10", P.gamma),
                pm(m["slopes"], e, "eta_0_10", P.eta)] for name, m, e in models]),
        "",
        "![impact](step1_impact_m_main.png)",
        "",
        "## Steps 2-3: dream controllers in DreamMarket(M_main, temperature), scored on TrueMarket",
        "",
        "Mode `variance` (as specified): every step samples a random member, with its predicted variance times T.",
        "",
    ]
    gap_hdr = ["dream objective", "real objective", "total gap", "world_model gap", "optimiser gap", "max trade %X"]
    gap = lambda r: [r["dream"], r["real"], r["total"], r["world_model"], r["optimiser"], round(r["max_trade_pct"], 2)]
    comp_hdr = ["dream E[IS]", "dream lam*Var", "real E[IS]", "real lam*Var"]
    comp = lambda r: [r["dream_mean"], r["dream_lamvar"], r["real_mean"], r["real_lamvar"]]
    md += [
        table(["temperature", *gap_hdr], [[t, *gap(r)] for t, r in R["step2"].items()]),
        "",
        "Cost split (objective = E[IS] + lam * Var[IS]):",
        "",
        table(["temperature", *comp_hdr], [[t, *comp(r)] for t, r in R["step2"].items()]),
        "",
        "![holdings](step2_holdings.png)",
        "",
        "Same controllers re-scored in the T = 1.0 variance-mode dream (learned price risk unscaled), and their "
        "mean holdings (fraction of X) after 10 and 14 of 20 steps:",
        "",
        table(["controller", "dream T=1 E[IS]", "dream T=1 lam*Var", "dream T=1 objective", "real E[IS]", "real lam*Var",
               "holdings step 10", "holdings step 14"],
              [[f"T={t}", R["risk_check"][t]["dream_T1_mean"], R["risk_check"][t]["dream_T1_lamvar"],
                R["risk_check"][t]["dream_T1_objective"], R["step2"][t]["real_mean"], R["step2"][t]["real_lamvar"],
                f"{R['risk_check'][t]['holdings_frac_step10']:.2f}", f"{R['risk_check'][t]['holdings_frac_step14']:.2f}"]
               for t in (str(TEMPERATURES[0]), str(TEMPERATURES[-1]))]),
        "",
        f"AC holds {R['risk_check']['ac_holdings_frac_step10']:.2f} after 10 steps. Buffer coverage (done == False): "
        f"max x_left_frac with t_left_frac <= 0.4 is {R['risk_check']['buffer']['max_x_left_frac_t_left_le_0.4']:.2f}; "
        f"rows with x_left_frac > 0.8 there: {R['risk_check']['buffer']['rows_x_left_gt_0.8_t_left_le_0.4']}.",
        "",
        "T = 0.1 and T = 1.5 vs AC (and TWAP):",
        "",
        "![holdings](step3_holdings_T0.1_T1.5.png)",
        "",
        "## Step 2 (epistemic mode): dream controllers in DreamMarket(M_main, temperature, mode=\"epistemic\")",
        "",
        "Each dream episode samples one ensemble member; its mean is ensemble mean + T * (member mean - ensemble mean), "
        "and its noise keeps the member's learned variance, so T moves only model uncertainty, not price risk.",
        "",
        table(["temperature", *gap_hdr], [[t, *gap(r)] for t, r in R["step2_epistemic"].items()]),
        "",
        table(["temperature", *comp_hdr], [[t, *comp(r)] for t, r in R["step2_epistemic"].items()]),
        "",
        "![holdings](step2_epistemic_holdings.png)",
        "",
        "## Step 4: ensemble-disagreement penalty (temperature 1.0, variance mode)",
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
        "## Step 5: iterative loop (temperature 1.0), collecting with the beta = 0.5 controller plus exploration",
        "",
        f"Each round appends {R['n_iter_episodes']} TrueMarket episodes (seeds {R['seeds']['iter_collect']}) to a copy "
        "of the buffer (`results/buffer_iter.parquet`; `data/buffer.parquet` is untouched). The collector is the latest "
        "beta = 0.5 controller (round 1: step 4's) with every trade multiplied by uniform(0.5, 1.5) (seeds "
        f"{R['seeds']['iter_explore']}), capped at the remaining shares. M_main is refit on done == False rows and both "
        "the temperature-1.0 controller (beta = 0) and the beta = 0.5 controller are retrained. Round 0 = step 2/4 "
        "controllers on the original M_main. Model diagnostics per round are in the step-1 table.",
        "",
        table(["round", "collector", "rows (done==False)", "beta=0 dream", "beta=0 real", "beta=0 world_model gap",
               "beta=0.5 dream", "beta=0.5 real", "beta=0.5 world_model gap", "beta=0.5 max trade %X"],
              [[0, "random", R["step1"]["rows"], *(lambda r0, r5: [r0["dream"], r0["real"], r0["world_model"], r5["dream"],
                r5["real"], r5["world_model"], round(r5["max_trade_pct"], 2)])(R["step2"]["1.0"], R["step4"]["0.5"])]]
              + [[e["round"], e["collector"], e["rows_done_false"], e["b0"]["dream"], e["b0"]["real"], e["b0"]["world_model"],
                  e["b05"]["dream"], e["b05"]["real"], e["b05"]["world_model"], round(e["b05"]["max_trade_pct"], 2)]
                 for e in R["step5"]]),
        "",
        "![holdings](step5_holdings.png)",
        "",
        "## Step 6 (bonus): M_all, trained on all rows including done == True",
        "",
    ]
    s6, au = R["step6"], R["done_audit"]
    sl = lambda s: [f"{s['gamma_0_50'] / P.gamma:.3f}", f"{s['eta_0_50'] / P.eta:.3f}"]
    md += [
        table(["model", "rows", "gamma 0-50% / truth", "eta 0-50% / truth", *gap_hdr], [
            ["M_main", R["step1"]["rows"], *sl(s1), *gap(s6["m_main"])],
            ["M_all", s6["rows"], *sl(s6["slopes"]), *gap(s6["m_all"])],
        ]),
        "",
        "How `collect.py` records rows, checked against TrueMarket: dS residual = dS + tau * gamma * v "
        "(should be sigma * sqrt(tau) * xi, mean 0, std 0.5); fill residual = fill_price - (S_prev - eta * v) "
        "(should be 0); S_prev is rebuilt per episode from S0 and the recorded dS.",
        "",
        table(["rows", "count", "dS resid mean ± SE", "dS resid std", "fill resid mean", "max |fill resid|",
               "mean n / X", "max n / X"],
              [[tag, a["rows"], f"{a['dS_resid_mean']:.4f} ± {a['dS_resid_se']:.4f}", f"{a['dS_resid_std']:.4f}",
                f"{a['fill_resid_mean']:.1e}", f"{a['fill_resid_maxabs']:.1e}", f"{a['n_frac_mean']:.3f}",
                f"{a['n_frac_max']:.3f}"] for tag, a in (("done == False", au["done_false"]), ("done == True", au["done_true"]))]),
        "",
        "![impact](step6_impact_m_all.png)",
        "",
        "![holdings](step6_holdings.png)",
        "",
        f"Total wall time: {R['wall_seconds'] / 60:.0f} min.",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(md))


STUDY_LABELS = {"variance_T0.1": "variance T=0.1 (M_main)", "variance_T1.0": "variance T=1.0 (M_main)",
                **{f"epistemic_T{t}": f"epistemic T={t} (M_main)" for t in TEMPERATURES},
                "epistemic_T1.0_beta0.5": "epistemic T=1.0, beta=0.5 (M_main)", "m_all_epistemic_T1.0": "epistemic T=1.0 (M_all)",
                **{f"loop_round{k}": f"loop round {k} (variance T=1.0, beta=0.5)" for k in range(N_ROUNDS + 1)}}


def seed_section(R: dict) -> list[str]:
    if "seed_study" not in R:
        return []
    S = R["seed_study"]
    pm = lambda d: f"{d['mean']:,.0f} ± {d['se']:,.0f}"
    cr = mean_se(S["c_real"])
    return [
        f"## Seed study: world_model gap over {len(S['seeds'])} independent training seeds",
        "",
        f"Seed s (s = {', '.join(map(str, S['seeds']))}) refits M_main / M_all / every loop model with world-model seed s, "
        "trains every controller (C_real included) with CMA-ES seed s, and runs its own step-5 chain with collection / "
        f"exploration seeds = the step-5 seeds + {S['seed_offset_collect_explore']} * s. Seed 0 is the main run above. "
        f"All scoring is on the same {R['n_eval']:,} CRN TrueMarket paths. world_model gap = real(controller_s) - "
        f"real(C_real_s); C_real real objective over seeds: {pm(cr)}. Values are mean ± SE across seeds (SE = std / sqrt(n)).",
        "",
        table(["config", *[f"seed {s}" for s in S["seeds"]], "mean ± SE", "> 0 at 2 SE"],
              [[STUDY_LABELS[c], *[f"{g:,.0f}" for g in S["gaps"][c]], pm(S["summary"][c]),
                "yes" if S["summary"][c]["gt_zero_2se"] else "no"] for c in S["gaps"]]),
        "",
        "Paired-by-seed differences (gap of B minus gap of A, same seed), significant when |mean| > 2 SE:",
        "",
        table(["A", "B", "B - A (mean ± SE)", "significant at 2 SE", "seeds with B < A"],
              [[STUDY_LABELS[c["a"]], STUDY_LABELS[c["b"]], f"{c['diff_b_minus_a']:,.0f} ± {c['se']:,.0f}",
                "**yes**" if c["significant_2se"] else "no",
                f"{sum(b < a for a, b in zip(S['gaps'][c['a']], S['gaps'][c['b']]))}/{len(S['seeds'])}"] for c in S["comparisons"]]),
        "",
    ]


def conclusions(R: dict) -> list[str]:
    f = lambda v: f"{v:,.0f}"
    s2, se2, rc, a, b = R["step2"], R["step2_epistemic"], R["risk_check"], R["done_audit"], R["bench"]
    lo, hi = str(TEMPERATURES[0]), str(TEMPERATURES[-1])
    sig = [R["step1"]["sigma"]["total"], R["step6"]["sigma"]["total"], *[e["sigma"]["total"] for e in R["step5"]]]
    se_g = [R["boot_se"][k]["gamma_0_10"] / P.gamma for k in R["boot_se"]]
    se_e = [R["boot_se"][k]["eta_0_10"] / P.eta for k in R["boot_se"]]
    slopes = {"m_main": R["step1"]["slopes"], "m_all": R["step6"]["slopes"], **{f"iter{e['round']}": e["slopes"] for e in R["step5"]}}
    max_z = max(abs(slopes[k][g] - P.gamma) / R["boot_se"][k][g] for k in slopes for g in ("gamma_0_50", "gamma_0_10"))
    wm = lambda d: [d[t]["world_model"] for t in d]
    epi_best = min(se2, key=lambda t: se2[t]["real"])
    pen_best = min(R["step4"], key=lambda beta: R["step4"][beta]["world_model"])
    rounds = R["step5"]
    return [
        f"1. **Data recording is consistent; no fix needed, buffer not regenerated.** On done == True rows "
        f"(the forced final sale) the dS residual vs TrueMarket is {a['done_true']['dS_resid_mean']:.4f} ± "
        f"{a['done_true']['dS_resid_se']:.4f} (std {a['done_true']['dS_resid_std']:.3f}, true sigma 0.5), the fill_price "
        f"residual is at most {a['done_true']['fill_resid_maxabs']:.0e}, and n_shares equals the remaining inventory; "
        f"done == False rows match the same way.",
        f"2. **Sigma is learned; gamma is not identified.** Mean predicted dS std is {min(sig):.4f}-{max(sig):.4f} "
        f"for every model (truth 0.5; the epistemic share is negligible). The bootstrap SE of gamma (0-10% X) is "
        f"{min(se_g):.2f}-{max(se_g):.2f}x truth in every model, and every learned gamma (both ranges, including M_all's "
        f"{R['step6']['slopes']['gamma_0_50'] / P.gamma:.2f} over 0-50%) is within {max_z:.1f} SE of truth. "
        f"eta (0-10%) has SE {min(se_e) * 100:.2f}-{max(se_e) * 100:.2f}% of truth. The earlier attribution of "
        f"the T = {lo} failure to gamma was wrong.",
        f"3. **The T = {lo} failure is price risk, scaled away by temperature.** Variance mode multiplies the learned "
        f"dS variance by T, so the T = {lo} dream sees ~{TEMPERATURES[0] ** 0.5 * 0.5:.2f} $/share/step of risk instead of 0.5: "
        f"dream lam*Var {f(s2[lo]['dream_lamvar'])} vs real {f(s2[lo]['real_lamvar'])}. It holds "
        f"{rc[lo]['holdings_frac_step10']:.2f} of X after 10 steps (AC {rc['ac_holdings_frac_step10']:.2f}). "
        f"Re-scored in the T = 1.0 dream, the same controller's lam*Var is {f(rc[lo]['dream_T1_lamvar'])}, matching the "
        f"real one, so the model's price risk is right and T caused the gap. The rest of the gap is E[IS]: dream "
        f"{f(s2[lo]['dream_mean'])} vs real {f(s2[lo]['real_mean'])}. That back-loaded path visits states with no data "
        f"(the buffer's max x_left with <= 40% of time left is {rc['buffer']['max_x_left_frac_t_left_le_0.4']:.2f}), "
        f"where the mean model extrapolates. T = {hi} is the mirror image: dream lam*Var {f(s2[hi]['dream_lamvar'])} "
        f"vs real {f(s2[hi]['real_lamvar'])}, so it front-loads and pays E[IS] {f(s2[hi]['real_mean'])} "
        f"(AC {f(b['ac']['mean'])}). In variance mode, T acts as a risk-aversion multiplier.",
        f"4. **Epistemic mode removes the temperature trap.** Real objectives are {f(min(r['real'] for r in se2.values()))}-"
        f"{f(max(r['real'] for r in se2.values()))} for all four T, with world_model gaps {f(min(wm(se2)))}-{f(max(wm(se2)))} "
        f"(variance mode: {f(min(wm(s2)))}-{f(max(wm(s2)))}). Dream and real lam*Var agree within "
        f"{f(max(abs(r['dream_lamvar'] - r['real_lamvar']) for r in se2.values()))}. The best is T = {epi_best}, real "
        f"{f(se2[epi_best]['real'])} (C_real {f(R['c_real']['objective'])}, AC {f(b['ac']['objective'])}).",
        f"5. **Ensemble penalty:** beta = {pen_best} gives the smallest world_model gap of step 4 ("
        + ", ".join(f"{f(r['world_model'])} at beta = {beta}" for beta, r in R["step4"].items()) + ").",
        "6. **The exploratory loop does not converge in 3 rounds.** world_model gap per round (beta = 0 / beta = 0.5): "
        + ", ".join(f"round {e['round']} {f(e['b0']['world_model'])} / {f(e['b05']['world_model'])}" for e in rounds)
        + f" (round 0: {f(R['step4']['0.0']['world_model'])} / {f(R['step4']['0.5']['world_model'])}). Negative gaps "
        "mean the controller beat C_real, which is itself " + f(R["step2"][lo]["optimiser"]) + " above AC. The learned "
        "gamma moves by about one bootstrap SE between rounds, so its changes are not informative.",
        f"7. **M_all:** world_model gap {f(R['step6']['m_all']['world_model'])} vs M_main's "
        f"{f(R['step6']['m_main']['world_model'])}; its dream underestimates E[IS] ({f(R['step6']['m_all']['dream_mean'])} vs "
        f"real {f(R['step6']['m_all']['real_mean'])}). Its gamma is not significant (point 2), and the done rows are recorded "
        "correctly (point 1), so neither explains this. The mechanism is untested.",
        *seed_conclusion(R),
    ]


def t_tail_2sided(t: float, df: int) -> float:
    """P(|T| > t) for Student's t with `df` degrees of freedom (numerical integration of the density)."""
    from math import exp, lgamma, pi, sqrt
    x = np.linspace(0.0, t, 200_001)
    pdf = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi) * (1 + x ** 2 / df) ** (-(df + 1) / 2)
    return float(1 - ((pdf[1:] + pdf[:-1]) * np.diff(x)).sum())


def sign_test_p(k: int, n: int) -> float:
    """One-sided sign test: P(at least k of n paired differences share a sign) under a fair coin."""
    from math import comb
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def seed_conclusion(R: dict) -> list[str]:
    if "seed_study" not in R:
        return ["", "Caveat: each controller is one CMA-ES run (seed 0); run-to-run training noise was not measured, so "
                "differences of a few hundred $ between controllers should not be over-read."]
    return []


def bottom_line(R: dict) -> list[str]:
    """Plain-language conclusions from the seed study (empty without one)."""
    if "seed_study" not in R:
        return []
    S = R["seed_study"]
    g, sm, n = S["gaps"], S["summary"], len(S["seeds"])
    by = {(c["a"], c["b"]): c for c in S["comparisons"]}
    pmc = lambda a, b: f"{by[(a, b)]['diff_b_minus_a']:+,.0f} ± {by[(a, b)]['se']:,.0f}"
    near = ["variance_T1.0", *(f"epistemic_T{t}" for t in TEMPERATURES if t != 0.1), "epistemic_T1.0_beta0.5", "loop_round0"]
    lo, hi = (round(fn(sm[c]["mean"] for c in near) / 50) * 50 for fn in (min, max))
    groups = {
        "the ensemble penalty (beta = 0.5 vs 0, epistemic T = 1.0)": [("epistemic_T1.0", "epistemic_T1.0_beta0.5")],
        "dream mode at T = 1 (variance vs epistemic)": [("variance_T1.0", "epistemic_T1.0")],
        "epistemic temperature (all 6 pairs of T)": [(c["a"], c["b"]) for c in S["comparisons"]
                                                     if c["a"].startswith("epistemic_T") and c["b"].startswith("epistemic_T")
                                                     and "beta" not in c["b"]],
        "M_all vs M_main (epistemic T = 1.0)": [("epistemic_T1.0", "m_all_epistemic_T1.0")],
    }
    def group_text(name, pairs):
        vals = (pmc(*pairs[0]) if len(pairs) == 1 else
                f"largest |difference| {max((by[p] for p in pairs), key=lambda c: abs(c['diff_b_minus_a']))['diff_b_minus_a']:+,.0f}")
        k = sum(by[p]["significant_2se"] for p in pairs)
        return f"{name}: {vals}" + (f" ({k}/{len(pairs)} pass 2 SE)" if len(pairs) > 1 else "")
    loop = [(c["a"], c["b"]) for c in S["comparisons"] if c["a"].startswith("loop") and c["b"].startswith("loop")]
    loop_sig = [p for p in loop if by[p]["significant_2se"]]
    last = ("loop_round0", f"loop_round{N_ROUNDS}")
    signs = {np.sign(by[p]["diff_b_minus_a"]) for p in loop_sig}
    loop_text = (f"the learning loop: {len(loop_sig)}/{len(loop)} round comparisons pass"
                 + (" (" + ", ".join(f"{STUDY_LABELS[b].split(' (')[0]} vs {STUDY_LABELS[a].split(' (')[0]} {pmc(a, b)}"
                                    for a, b in loop_sig) + (", in opposite directions" if len(signs) > 1 else "") + ")"
                    if loop_sig else "")
                 + f"; round {N_ROUNDS} vs round 0 is {pmc(*last)}")
    texts = {name: group_text(name, pairs) for name, pairs in groups.items()}
    effect = {name: any(by[p]["significant_2se"] for p in pairs) for name, pairs in groups.items()}
    texts["loop"], effect["loop"] = loop_text, by[last]["significant_2se"]
    none_ = [t for name, t in texts.items() if not effect[name]]
    some = [t for name, t in texts.items() if effect[name]]
    v01, v10 = g["variance_T0.1"], g["variance_T1.0"]
    k = sum(a > b for a, b in zip(v01, v10))
    p_sign = sign_test_p(k, n)
    top = int(np.argmax(v01))
    rest = [v for i, v in enumerate(v01) if i != top]
    v_sig = by[("variance_T0.1", "variance_T1.0")]["significant_2se"]
    n_tests, n_pass = len(S["comparisons"]), sum(c["significant_2se"] for c in S["comparisons"])
    fp = t_tail_2sided(2.0, n - 1)
    from math import comb
    p_chance = sum(comb(n_tests, i) * fp ** i * (1 - fp) ** (n_tests - i) for i in range(n_pass, n_tests + 1))
    return [
        f"**Bottom line ({n} independent training seeds, same {N_EVAL:,} CRN paths; mean ± SE across seeds).**",
        "",
        f"- **Dream-trained controllers cost about {lo:,}-{hi:,} more than C_real at T near 1** (world_model gap; "
        + ", ".join(f"{STUDY_LABELS[c]} {sm[c]['mean']:,.0f} ± {sm[c]['se']:,.0f}" for c in near)
        + f"; C_real {mean_se(S['c_real'])['mean']:,.0f} ± {mean_se(S['c_real'])['se']:,.0f}).",
        *([f"- **No significant effect** (paired by seed, 2 SE) of: " + "; ".join(none_) + "."] if none_ else []),
        *([f"- **Significant effect** (paired by seed, 2 SE) of: " + "; ".join(some) + "."] if some else []),
        f"- **Variance-mode T = 0.1 is worse than T = 1.0 in {k} of {n} seeds** (one-sided sign test p = "
        f"{round(p_sign * 2 ** n)}/{2 ** n} = {p_sign:.3g}). Its mean gap ({sm['variance_T0.1']['mean']:,.0f} ± "
        f"{sm['variance_T0.1']['se']:,.0f}) is {'driven by' if v01[top] > sum(rest) else 'largest at'} seed {top} ({v01[top]:,.0f}; the other seeds are "
        f"{min(rest):,.0f}-{max(rest):,.0f}, mean {np.mean(rest):,.0f}). The paired 2-SE test "
        f"{'passes' if v_sig else 'does not pass'} ({pmc('variance_T0.1', 'variance_T1.0')}).",
        f"- **{n_pass} passes out of {n_tests} tests are "
        f"{'consistent with chance' if p_chance > 0.05 else 'more than chance alone would give'}.** With {n} seeds, "
        f"|mean| > 2 SE is a t-test with {n - 1} df and a false-positive rate of {fp:.1%}, so about {n_tests * fp:.1f} of "
        f"{n_tests} null comparisons would pass by chance; P(>= {n_pass} passes) = {p_chance:.2f} if the tests were "
        "independent (they share controllers, so they are not).",
        "",
        "Points 1-2 below diagnose the data and models; points 3-7 compare single controllers trained with seed 0 and "
        "their between-controller differences are not established unless the bottom line says so.",
        "",
    ]


if __name__ == "__main__":
    main()
