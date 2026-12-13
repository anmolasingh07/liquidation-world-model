"""v3 experiment: 5-member Ensemble on all rows of data/buffer_sqrt.parquet in the sqrt market
(intraday=2, fill_noise=0.02), epistemic T=1.0 dream controllers and C_real for seeds 0-4,
scored on 20,000 CRN paths against ac_sqrt optimum, TWAP, plugin_linear_sqrt and plugin_power.

Writes everything to results_v3/ only; never touches results/, results_v2/ or site/.

    .venv/bin/python run_v3.py [--workers 8] [--generations 300] [--report-only]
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
import ac_sqrt
from controller import ControllerBatch
from evaluate import batch_evaluate, batch_rollout, benchmarks, decompose, plugin_linear_sqrt, plugin_power
from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, TrueMarket, sqrt_market, volume_profile
from run_experiment import learned_sigma, max_trade_pct, mean_se
from train import train
from world_model import DreamMarket, Ensemble

SEEDS = [0, 1, 2, 3, 4]  # world-model seed == CMA-ES (train) seed
EVAL_TRUE = 1  # TrueMarket seed of the 20,000 CRN scoring paths (as v1/v2)
EVAL_DREAM = 2  # DreamMarket seed for dream objectives (as v1/v2)
N_EVAL = 20_000
K = 5
TEMPERATURE = 1.0
MODE = "epistemic"
IMPACT = "sqrt"
INTRADAY = 2.0
FILL_NOISE = SQRT_FILL_NOISE
C = SQRT_C
GRID = 20  # zero-trade diagnostic: GRID x GRID cells of (t_left_frac, x_left_frac)
IMPACT_T_LEFTS = (1.0, 0.5, 0.05)
IMPACT_MAX_FRAC = 0.45
IMPACT_N_POINTS = 46  # 0%, 1%, ..., 45% of X

P = MarketParams()
BUFFER = Path("data/buffer_sqrt.parquet")
OUT = Path("results_v3")
MODELS = OUT / "models"
CTRLS = OUT / "controllers"


def set_out(out: str) -> None:
    global OUT, MODELS, CTRLS
    OUT = Path(out)
    MODELS, CTRLS = OUT / "models", OUT / "controllers"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def true_market(seed: int) -> TrueMarket:
    return sqrt_market(P, seed=seed, intraday=INTRADAY)


def true_batch(n: int = N_EVAL):
    return true_market(EVAL_TRUE).batch(1, n)


def capture(x: float, twap: float, opt: float) -> float:
    """Fraction of the TWAP-to-optimum gap captured: (TWAP - x) / (TWAP - optimum)."""
    return float((twap - x) / (twap - opt))


# ---- world models --------------------------------------------------------------------------------
def model_sigma(ens: Ensemble, df: pd.DataFrame, chunk: int = 50_000) -> dict:
    """Mean predicted std of dS (aleatoric + epistemic), computed over chunks to bound per-worker memory."""
    sig = [(learned_sigma(ens, df.iloc[i : i + chunk]), len(df.iloc[i : i + chunk])) for i in range(0, len(df), chunk)]
    avg = lambda k: float(sum(v[k] * n for v, n in sig) / len(df))
    return {"sigma": avg("total"), "sigma_aleatoric": avg("aleatoric")}


def fit_job(s: int, out: str) -> dict:
    torch.set_num_threads(1)
    set_out(out)
    buf = pd.read_parquet(BUFFER)
    path = MODELS / f"ens_s{s}.pt"
    ens = Ensemble(K=K, params=P, seed=s).fit(buf)
    ens.save(path)
    return {"seed": s, "path": str(path), "sha256": sha(path), "rows": len(buf), **model_sigma(ens, buf)}


# ---- controllers ---------------------------------------------------------------------------------
def ctrl_job(spec: dict, out: str, n_eval: int = N_EVAL) -> dict:
    """Train with train.train (same CMA-ES settings as v1/v2) on the batched market, score on CRN paths."""
    torch.set_num_threads(1)
    set_out(out)
    cache = CTRLS / f"{spec['name']}.json"
    if cache.exists() and (cached := json.loads(cache.read_text()))["spec"] == spec and cached.get("n_eval") == n_eval:
        return cached
    t0 = time.time()
    if spec["market"] == "true":
        factory = lambda s: true_market(s)
    else:
        ens = Ensemble.load(spec["model"])
        factory = lambda s: DreamMarket(ens, spec["temperature"], seed=s, mode=spec["mode"])
    ctrl, history = train(factory, P, generations=spec["generations"], seed=spec["train_seed"])
    one = ControllerBatch(ctrl.theta, n_eval, X=P.X)
    holdings, _ = batch_rollout(one, true_batch(n_eval))
    real = batch_evaluate(one, true_batch(n_eval))
    identical = bool(np.allclose(holdings, holdings[0]))
    res = {
        "spec": spec,
        "n_eval": n_eval,
        "theta": ctrl.theta.tolist(),
        "final_best_fitness": history[-1],
        "real": real,
        "analytic": ac_sqrt.objective(P, holdings[0], c=C, fill_noise=FILL_NOISE, intraday=INTRADAY) if identical else None,
        "holdings": holdings[0].tolist(),
        "holdings_all_paths_identical": identical,
        "max_trade_pct": max_trade_pct(holdings[0]),
    }
    if spec["market"] == "dream":
        res["dream"] = batch_evaluate(
            one, DreamMarket(ens, spec["temperature"], seed=EVAL_DREAM, mode=spec["mode"]).batch(1, n_eval)
        )
    res["seconds"] = time.time() - t0
    cache.write_text(json.dumps(res, indent=1))
    print(f"[done] {spec['name']}: real {res['real']['objective']:.1f} ({res['seconds']:.0f}s)", flush=True)
    return res


def c_real_spec(s: int, G: int) -> dict:
    return {
        "name": f"c_real_s{s}",
        "market": "true",
        "impact": IMPACT,
        "intraday": INTRADAY,
        "fill_noise": FILL_NOISE,
        "generations": G,
        "train_seed": s,
    }


def dream_spec(s: int, G: int, model: dict) -> dict:
    return {
        "name": f"dream_s{s}",
        "market": "dream",
        "model": model["path"],
        "model_sha256": model["sha256"],
        "temperature": TEMPERATURE,
        "beta": 0.0,
        "mode": MODE,
        "generations": G,
        "train_seed": s,
    }


# ---- diagnostics ---------------------------------------------------------------------------------
def impact_curves_grid(ens: Ensemble) -> dict:
    """Learned vs true temporary and permanent impact for n/X in 0..45% at t_left_frac in (1.0, 0.5, 0.05).

    At t_left_frac = 1.0: x_left_frac = 1.0.
    At t_left_frac = 0.5: x_left_frac = 0.5 (on-distribution mid-day inventory >= 0.45).
    At t_left_frac = 0.05: forced final sale (done=True), so x_left_frac == n/X.
    """
    n_frac = np.linspace(0.0, IMPACT_MAX_FRAC, IMPACT_N_POINTS)
    n = n_frac * P.X
    V = volume_profile(P.N, INTRADAY)
    out = {"n_frac": n_frac.tolist(), "t_left": {}}
    for tl in IMPACT_T_LEFTS:
        k_idx = P.N - int(round(tl * P.N))  # 0-indexed period: 0 (k=1), 10 (k=11), 19 (k=20)
        V_k = float(V[k_idx])
        if np.isclose(tl, 1.0):
            x_left = np.ones_like(n_frac)
        elif np.isclose(tl, 0.5):
            x_left = np.full_like(n_frac, 0.5)
        else:
            x_left = n_frac.copy()  # final step: forced sale means x_left_frac == n/X
        obs = np.column_stack([np.full_like(n_frac, tl), x_left, np.zeros_like(n_frac)])
        means, _ = ens.predict_members(obs, n, np.full_like(n, P.S0))
        mean = means.mean(0)  # (N_pts, 2): (dS, fill_price)
        temp_learned = P.S0 - mean[:, 1]
        temp_true = C * np.sqrt(n / V_k)
        perm_learned = -mean[:, 0]
        perm_true = P.gamma * n
        temp_err = temp_learned - temp_true
        perm_err = perm_learned - perm_true
        out["t_left"][f"{tl:g}"] = {
            "t_left_frac": float(tl),
            "step": int(k_idx + 1),
            "V_k": V_k,
            "temp_learned": temp_learned.tolist(),
            "temp_true": temp_true.tolist(),
            "perm_learned": perm_learned.tolist(),
            "perm_true": perm_true.tolist(),
            "temp_rmse": float(np.sqrt(np.mean(temp_err**2))),
            "temp_max_abs": float(np.max(np.abs(temp_err))),
            "perm_rmse": float(np.sqrt(np.mean(perm_err**2))),
            "perm_max_abs": float(np.max(np.abs(perm_err))),
        }
    return out


def zero_trade_grid(ens: Ensemble) -> dict:
    """Predicted E[dS] at n_shares = 0 (truth 0) at the centre of each GRID x GRID (t_left_frac, x_left_frac) cell."""
    t = (P.N - np.arange(GRID)) / P.N
    x = (np.arange(GRID) + 0.5) / GRID
    tt, xx = np.meshgrid(t, x, indexing="ij")
    obs = np.column_stack([tt.ravel(), xx.ravel(), np.zeros(tt.size)])
    means, _ = ens.predict_members(obs, np.zeros(len(obs)), np.full(len(obs), P.S0))
    members = means[..., 0].reshape(ens.K, GRID, GRID)
    mean = members.mean(0)
    i, j = np.unravel_index(np.abs(mean).argmax(), mean.shape)
    return {
        "t_left_frac": t.tolist(),
        "x_left_frac": x.tolist(),
        "mean": mean.tolist(),
        "max_abs": float(np.abs(mean).max()),
        "argmax": {"t_left_frac": float(t[i]), "x_left_frac": float(x[j])},
        "mean_abs": float(np.abs(mean).mean()),
        "max_abs_member": float(np.abs(members).max()),
    }


def run_diagnostics(fits: list[dict], buf: pd.DataFrame) -> tuple[dict, dict]:
    models = {f"v3_s{f['seed']}": Ensemble.load(f["path"]) for f in fits}
    impact = {"n_frac": np.linspace(0.0, IMPACT_MAX_FRAC, IMPACT_N_POINTS).tolist(), "models": {}}
    for name, m in models.items():
        impact["models"][name] = impact_curves_grid(m)
    rows = np.zeros((GRID, GRID), dtype=int)
    ti = np.rint((1 - buf["t_left_frac"].to_numpy()) * P.N).astype(int)
    xi = np.clip(np.floor(buf["x_left_frac"].to_numpy() * GRID + 1e-9).astype(int), 0, GRID - 1)
    np.add.at(rows, (ti, xi), 1)
    zt = {
        "models": {name: zero_trade_grid(m) for name, m in models.items()},
        "buffer_rows": rows.tolist(),
        "sigma_true": P.sigma,
    }
    return impact, zt


# ---- stats ---------------------------------------------------------------------------------------
def paired(a, b, label: str) -> dict:
    """Paired-by-seed test of a - b at 2 SE."""
    diff = np.subtract(a, b)
    d = mean_se(diff)
    return {
        "test": label,
        "diff": d["mean"],
        "se": d["se"],
        "n": d["n"],
        "per_seed": diff.tolist(),
        "significant_2se": bool(abs(d["mean"]) > 2 * d["se"]),
    }


def compute(
    fits: list[dict],
    ctrls: dict,
    bench: dict,
    plug_lin: dict,
    plug_pow: dict,
    buf: pd.DataFrame,
    G: int,
    seeds: list[int] = SEEDS,
    n_eval: int = N_EVAL,
) -> dict:
    opt = bench["ac_sqrt"]["objective"]
    twap = bench["twap"]["objective"]
    pl_obj = bench["plugin_linear_sqrt"]["objective"]
    pp_obj = bench["plugin_power"]["objective"]

    real = lambda n: ctrls[n]["real"]["objective"]
    c_real = [real(f"c_real_s{s}") for s in seeds]
    dream = [real(f"dream_s{s}") for s in seeds]
    gaps = [decompose(d, c, opt)["world_model"] for d, c in zip(dream, c_real)]
    opt_gaps = [c - opt for c in c_real]

    c_real_cap = [capture(x, twap, opt) for x in c_real]
    dream_cap = [capture(x, twap, opt) for x in dream]

    tests = [
        paired(dream, [pl_obj] * len(seeds), "dream - plugin_linear_sqrt"),
        paired(dream, [pp_obj] * len(seeds), "dream - plugin_power"),
        paired(dream, c_real, "dream - C_real (world_model gap)"),
        paired(c_real, [pl_obj] * len(seeds), "C_real - plugin_linear_sqrt"),
        paired(c_real, [pp_obj] * len(seeds), "C_real - plugin_power"),
    ]

    gap_ms = mean_se(gaps)
    return {
        "seeds": list(seeds),
        "generations": G,
        "n_eval": n_eval,
        "K": K,
        "temperature": TEMPERATURE,
        "beta": 0.0,
        "mode": MODE,
        "market": {"impact": IMPACT, "intraday": INTRADAY, "fill_noise": FILL_NOISE, "c": C},
        "eval_true_seed": EVAL_TRUE,
        "eval_dream_seed": EVAL_DREAM,
        "buffer": {
            "path": str(BUFFER),
            "sha256": sha(BUFFER),
            "rows": len(buf),
            "episodes": int(buf["episode_id"].nunique()),
            "done_rows": int(buf["done"].sum()),
        },
        "world_models": fits,
        "bench": bench,
        "schedules": {
            "ac_sqrt": ac_sqrt.optimal_holdings(P, c=C, fill_noise=FILL_NOISE, intraday=INTRADAY).tolist(),
            "twap": ac.twap_holdings(P).tolist(),
            "plugin_linear_sqrt": plug_lin["holdings"].tolist(),
            "plugin_power": plug_pow["holdings"].tolist(),
        },
        "plugin_linear_sqrt": {k: plug_lin[k] for k in ("estimates", "se", "n_rows")},
        "plugin_power": {k: plug_pow[k] for k in ("estimates", "se", "n_rows", "n_fit")},
        "capture": {
            "ac_sqrt": capture(opt, twap, opt),
            "twap": capture(twap, twap, opt),
            "plugin_linear_sqrt": capture(pl_obj, twap, opt),
            "plugin_power": capture(pp_obj, twap, opt),
            "c_real": {"per_seed": c_real_cap, **mean_se(c_real_cap)},
            "dream": {"per_seed": dream_cap, **mean_se(dream_cap)},
        },
        "c_real": {"per_seed": c_real, **mean_se(c_real)},
        "dream": {
            "per_seed": dream,
            **mean_se(dream),
            "dream_objective": [ctrls[f"dream_s{s}"]["dream"]["objective"] for s in seeds],
        },
        "world_model_gap": {"per_seed": gaps, **gap_ms, "zero_within_2se": bool(abs(gap_ms["mean"]) <= 2 * gap_ms["se"])},
        "optimiser_gap": mean_se(opt_gaps),
        "tests": tests,
        "controllers": {
            k: {
                kk: v[kk]
                for kk in (
                    "theta",
                    "holdings",
                    "max_trade_pct",
                    "real",
                    "analytic",
                    "dream",
                    "seconds",
                    "final_best_fitness",
                    "holdings_all_paths_identical",
                )
                if kk in v
            }
            for k, v in ctrls.items()
        },
    }


# ---- plots ---------------------------------------------------------------------------------------
def plot_schedules(R: dict) -> None:
    import matplotlib.pyplot as plt

    seeds = R["seeds"]
    t = np.arange(P.N + 1) * P.tau
    k = np.arange(1, P.N + 1)
    H_dream = np.array([R["controllers"][f"dream_s{s}"]["holdings"] for s in seeds])
    H_real = np.array([R["controllers"][f"c_real_s{s}"]["holdings"] for s in seeds])
    h_opt = np.asarray(R["schedules"]["ac_sqrt"])
    h_pl = np.asarray(R["schedules"]["plugin_linear_sqrt"])
    h_pp = np.asarray(R["schedules"]["plugin_power"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    # Left panel: holdings x_k / X
    for h in H_dream:
        ax1.plot(t, h / P.X, color="#1f77b4", alpha=0.25, lw=1.0)
    for h in H_real:
        ax1.plot(t, h / P.X, color="#ff7f0e", alpha=0.25, lw=1.0)
    ax1.plot(t, H_dream.mean(0) / P.X, color="#1f77b4", lw=2.2, label="dream (mean, seeds 0-4)")
    ax1.plot(t, H_real.mean(0) / P.X, color="#ff7f0e", lw=2.2, label="C_real (mean, seeds 0-4)")
    ax1.plot(t, h_pl / P.X, color="#d62728", lw=1.8, ls="-.", label="plugin_linear_sqrt")
    ax1.plot(t, h_pp / P.X, color="#2ca02c", lw=1.8, ls=":", label="plugin_power")
    ax1.plot(t, h_opt / P.X, "k--", lw=2.2, label="ac_sqrt optimum")
    ax1.set_xlabel("time t")
    ax1.set_ylabel("holdings x / X")
    ax1.set_title("Holdings schedules")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right panel: per-period trades n_k / X (%)
    tr = lambda h: 100.0 * ac.trades(h) / P.X
    for h in H_dream:
        ax2.plot(k, tr(h), color="#1f77b4", alpha=0.25, lw=1.0)
    for h in H_real:
        ax2.plot(k, tr(h), color="#ff7f0e", alpha=0.25, lw=1.0)
    ax2.plot(k, tr(H_dream.mean(0)), color="#1f77b4", lw=2.2, marker="o", ms=3, label="dream (mean)")
    ax2.plot(k, tr(H_real.mean(0)), color="#ff7f0e", lw=2.2, marker="o", ms=3, label="C_real (mean)")
    ax2.plot(k, tr(h_pl), color="#d62728", lw=1.8, ls="-.", label="plugin_linear_sqrt")
    ax2.plot(k, tr(h_pp), color="#2ca02c", lw=1.8, ls=":", label="plugin_power")
    ax2.plot(k, tr(h_opt), "k--", lw=2.2, label="ac_sqrt optimum")
    ax2.set_xlabel("period k")
    ax2.set_ylabel("trade size n_k / X (%)")
    ax2.set_title("Per-period trades (U-shaped volume V_k)")
    ax2.set_xticks(range(1, P.N + 1, 2))
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.savefig(OUT / "schedules.png", dpi=130)
    plt.close(fig)


def plot_impact_curves(R: dict) -> None:
    import matplotlib.pyplot as plt

    imp = R["impact_curves"]
    n_frac = np.asarray(imp["n_frac"])
    n_pct = 100.0 * n_frac
    n_shares = n_frac * P.X
    models = imp["models"]
    names = list(models)
    pl_eta = R["plugin_linear_sqrt"]["estimates"]["eta"]
    pp_c, pp_p = R["plugin_power"]["estimates"]["c"], R["plugin_power"]["estimates"]["p"]

    fig, axes = plt.subplots(2, len(IMPACT_T_LEFTS), figsize=(13, 7.2), sharex=True, constrained_layout=True)
    for col, tl in enumerate(IMPACT_T_LEFTS):
        key = f"{tl:g}"
        ax_t, ax_p = axes[0, col], axes[1, col]
        ref = models[names[0]]["t_left"][key]
        t_curves = np.array([models[m]["t_left"][key]["temp_learned"] for m in names])
        p_curves = np.array([models[m]["t_left"][key]["perm_learned"] for m in names])

        for c_i in t_curves:
            ax_t.plot(n_pct, c_i, color="#1f77b4", alpha=0.28, lw=1.0)
        ax_t.plot(n_pct, t_curves.mean(0), color="#1f77b4", lw=2.0, label="ensemble mean")
        ax_t.plot(n_pct, ref["temp_true"], "k--", lw=2.0, label="true sqrt")
        ax_t.plot(n_pct, pl_eta * n_shares / P.tau, color="#d62728", lw=1.3, ls="-.", label="plugin_linear_sqrt")
        ax_t.plot(n_pct, pp_c * n_shares**pp_p, color="#2ca02c", lw=1.3, ls=":", label="plugin_power")
        ax_t.set_title(f"t_left_frac = {tl:g} (step {ref['step']}, V_k = {ref['V_k']:.2f})", fontsize=10)
        ax_t.grid(alpha=0.3)
        if col == 0:
            ax_t.set_ylabel("temporary impact S_{k-1} - fill ($/share)")
            ax_t.legend(fontsize=8)

        for c_i in p_curves:
            ax_p.plot(n_pct, c_i, color="#1f77b4", alpha=0.28, lw=1.0)
        ax_p.plot(n_pct, p_curves.mean(0), color="#1f77b4", lw=2.0, label="ensemble mean")
        ax_p.plot(n_pct, ref["perm_true"], "k--", lw=2.0, label="true linear")
        ax_p.set_xlabel("trade size n / X (%)")
        ax_p.grid(alpha=0.3)
        if col == 0:
            ax_p.set_ylabel("permanent impact -dS ($/share)")
            ax_p.legend(fontsize=8)

    fig.savefig(OUT / "impact_curves.png", dpi=130)
    plt.close(fig)


def plot_zero_trade(Z: dict) -> None:
    import matplotlib.pyplot as plt

    names = list(Z["models"])
    vmax = max(Z["models"][n]["max_abs"] for n in names)
    fig, axes = plt.subplots(1, len(names), figsize=(13, 3.6), sharex=True, sharey=True, constrained_layout=True)
    if len(names) == 1:
        axes = [axes]
    for ax, n in zip(axes, names):
        g = Z["models"][n]
        im = ax.imshow(
            np.asarray(g["mean"]),
            cmap="RdBu_r",
            vmin=-vmax,
            vmax=vmax,
            origin="upper",
            aspect="auto",
            extent=[0, 1, 0.5 / P.N, 1 + 0.5 / P.N],
        )
        ax.set_title(f"{n}\nmax |dS| = {g['max_abs']:.2e}", fontsize=9)
        ax.set_xlabel("x_left_frac")
    axes[0].set_ylabel("t_left_frac")
    fig.colorbar(im, ax=axes, label="predicted E[dS] at n = 0 (truth 0)")
    fig.savefig(OUT / "zero_trade_dS.png", dpi=120)
    plt.close(fig)


def plots(R: dict) -> None:
    plot_schedules(R)
    plot_impact_curves(R)
    plot_zero_trade(R["zero_trade"])


# ---- markdown ------------------------------------------------------------------------------------
def f0(v: float) -> str:
    return f"{v:,.0f}"


def pm(d: dict) -> str:
    return f"{d['mean']:,.0f} ± {d['se']:,.0f}"


def pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def pm_pct(d: dict) -> str:
    return f"{100 * d['mean']:.1f}% ± {100 * d['se']:.1f}%"


def _qualitative_verdict(R: dict) -> list[str]:
    """Top-of-file qualitative verdict before any numbers appear."""
    tests = {t["test"]: t for t in R["tests"]}
    t_lin = tests["dream - plugin_linear_sqrt"]
    t_pow = tests["dream - plugin_power"]
    t_gap = tests["dream - C_real (world_model gap)"]

    if t_lin["significant_2se"] and t_lin["diff"] < 0:
        v1 = "Yes — the dream trader beats `plugin_linear_sqrt` at two standard errors (lower objective across seeds)."
    elif t_lin["significant_2se"] and t_lin["diff"] > 0:
        v1 = "No — the dream trader is worse than `plugin_linear_sqrt` at two standard errors."
    else:
        v1 = "No — the dream trader is indistinguishable from `plugin_linear_sqrt` at two standard errors."

    if t_pow["significant_2se"] and t_pow["diff"] < 0:
        v2 = "The dream trader beats `plugin_power` at two standard errors (lower objective across seeds)."
    elif t_pow["significant_2se"] and t_pow["diff"] > 0:
        v2 = "The dream trader trails `plugin_power` at two standard errors (higher objective across seeds)."
    else:
        v2 = "The dream trader is indistinguishable from `plugin_power` at two standard errors."

    if not t_gap["significant_2se"]:
        v3 = "The dream trader's `world_model` gap to `C_real` is indistinguishable from zero at two standard errors."
    elif t_gap["diff"] > 0:
        v3 = "The dream trader has a positive `world_model` gap to `C_real` (worse than `C_real` at two standard errors)."
    else:
        v3 = "The dream trader has a negative `world_model` gap to `C_real` (better than `C_real` at two standard errors)."

    return [
        "## Headline",
        "",
        f"- **Dream vs `plugin_linear_sqrt`:** {v1}",
        f"- **Dream vs `plugin_power`:** {v2}",
        f"- **World-model gap to `C_real`:** {v3}",
        "",
    ]


def write_markdown(R: dict) -> None:
    b, cap, g = R["bench"], R["capture"], R["world_model_gap"]
    opt = b["ac_sqrt"]["objective"]
    tests = R["tests"]

    L = ["# v3 results", ""]
    L += _qualitative_verdict(R)

    L += [
        "## Setup",
        "",
        f"Sqrt market (`impact=\"sqrt\"`, `intraday={R['market']['intraday']:g}`, `fill_noise={R['market']['fill_noise']}`, "
        f"`c={R['market']['c']:.6f}`), buffer `{R['buffer']['path']}` ({R['buffer']['rows']:,} rows, "
        f"{R['buffer']['episodes']:,} episodes, {R['buffer']['done_rows']:,} `done` rows). "
        f"For seeds {R['seeds'][0]}-{R['seeds'][-1]}: `Ensemble(K={R['K']})` fit on all buffer rows, epistemic "
        f"`T={R['temperature']}` (`beta=0`) dream controller and `C_real` trained with `train.train` "
        f"({R['generations']} generations, popsize 64, 16 rollouts, sigma0 0.5, decay 0.98). "
        f"All policies scored on the same {R['n_eval']:,} CRN sqrt-market paths (seed {R['eval_true_seed']}).",
        "",
        "## 1. Scoring on 20,000 CRN paths",
        "",
        "Capture = `(TWAP - x) / (TWAP - optimum)` on the CRN paths.",
        "",
        "| policy | CRN objective (mean ± SE) | capture | analytic objective | gap to optimum |",
        "|---|---|---|---|---|",
    ]
    for label, key in (
        ("true optimum (`ac_sqrt`)", "ac_sqrt"),
        ("TWAP", "twap"),
        ("`plugin_linear_sqrt`", "plugin_linear_sqrt"),
        ("`plugin_power`", "plugin_power"),
    ):
        L.append(
            f"| {label} | {f0(b[key]['objective'])} | {pct(cap[key])} | {f0(b[key]['analytic'])} | "
            f"{b[key]['objective'] - opt:,.1f} |"
        )
    c_ana = mean_se([R["controllers"][f"c_real_s{s}"]["analytic"] for s in R["seeds"]])
    d_ana = mean_se([R["controllers"][f"dream_s{s}"]["analytic"] for s in R["seeds"]])
    L.append(f"| `C_real` | {pm(R['c_real'])} | {pm_pct(cap['c_real'])} | {pm(c_ana)} | {pm(R['optimiser_gap'])} |")
    L.append(
        f"| `dream` (epistemic T=1.0) | {pm(R['dream'])} | {pm_pct(cap['dream'])} | {pm(d_ana)} | "
        f"{pm(mean_se(np.subtract(R['dream']['per_seed'], opt)))} |"
    )

    L += [
        "",
        "| seed | `C_real` | `dream` | `world_model` gap | `dream` capture | `C_real` capture | dream obj in dream |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, s in enumerate(R["seeds"]):
        L.append(
            f"| {s} | {f0(R['c_real']['per_seed'][i])} | {f0(R['dream']['per_seed'][i])} | {f0(g['per_seed'][i])} | "
            f"{pct(cap['dream']['per_seed'][i])} | {pct(cap['c_real']['per_seed'][i])} | "
            f"{f0(R['dream']['dream_objective'][i])} |"
        )

    L += [
        "",
        "## 2. Paired-by-seed 2-SE tests (n = 5)",
        "",
        "Negative `diff` means the first policy achieves a lower (better) objective than the second.",
        "",
        "| test | diff | SE | per seed | significant at 2 SE |",
        "|---|---|---|---|---|",
    ]
    for t in tests:
        L.append(
            f"| {t['test']} | {t['diff']:,.0f} | {t['se']:,.0f} | {', '.join(f0(v) for v in t['per_seed'])} | "
            f"{'yes' if t['significant_2se'] else 'no'} |"
        )

    L += [
        "",
        "## 3. Schedules",
        "",
        "![schedules](schedules.png)",
        "",
        "## 4. Learned vs true impact curves (n/X in 0-45%)",
        "",
        "Evaluated at `t_left_frac` in {1.0, 0.5, 0.05} (`x_left_frac` = 1.0, 0.5, and `n/X` respectively; "
        "`last_return = 0`). Each entry is the mean ± SE across seeds 0-4 of the ensemble-mean error.",
        "",
        "| t_left_frac | step | V_k | temp RMSE ($/sh) | temp max abs ($/sh) | perm RMSE ($/sh) | perm max abs ($/sh) |",
        "|---|---|---|---|---|---|---|",
    ]
    imp_models = R["impact_curves"]["models"]
    m_names = list(imp_models)
    for tl in IMPACT_T_LEFTS:
        key = f"{tl:g}"
        ref = imp_models[m_names[0]]["t_left"][key]
        trmse = mean_se([imp_models[m]["t_left"][key]["temp_rmse"] for m in m_names])
        tmax = mean_se([imp_models[m]["t_left"][key]["temp_max_abs"] for m in m_names])
        prmse = mean_se([imp_models[m]["t_left"][key]["perm_rmse"] for m in m_names])
        pmax = mean_se([imp_models[m]["t_left"][key]["perm_max_abs"] for m in m_names])
        L.append(
            f"| {tl:g} | {ref['step']} | {ref['V_k']:.3f} | {trmse['mean']:.4f} ± {trmse['se']:.4f} | "
            f"{tmax['mean']:.4f} ± {tmax['se']:.4f} | {prmse['mean']:.4f} ± {prmse['se']:.4f} | "
            f"{pmax['mean']:.4f} ± {pmax['se']:.4f} |"
        )
    L += ["", "![impact curves](impact_curves.png)", ""]

    Z = R["zero_trade"]
    L += [
        "## 5. Zero-trade dS diagnostic",
        "",
        f"Predicted E[dS] at `n_shares = 0` (truth 0) over the {GRID}x{GRID} `(t_left_frac, x_left_frac)` grid "
        f"(`last_return = 0`). True per-step dS std is `sigma = {Z['sigma_true']}`.",
        "",
        "| model | max abs over grid | at (t_left, x_left) | mean abs | max abs over single members |",
        "|---|---|---|---|---|",
    ]
    for name, zm in Z["models"].items():
        a = zm["argmax"]
        L.append(
            f"| {name} | {zm['max_abs']:.2e} | ({a['t_left_frac']:.2f}, {a['x_left_frac']:.3f}) | "
            f"{zm['mean_abs']:.2e} | {zm['max_abs_member']:.2e} |"
        )
    worst = max(Z["models"][n]["max_abs"] for n in Z["models"])
    L += ["", f"Worst max |predicted zero-trade dS| across seeds: `{worst:.2e}`.", "", "![zero-trade dS](zero_trade_dS.png)", ""]

    pl_e, pl_s = R["plugin_linear_sqrt"]["estimates"], R["plugin_linear_sqrt"]["se"]
    pp_e, pp_s = R["plugin_power"]["estimates"], R["plugin_power"]["se"]
    L += [
        "## 6. Plug-in parameter estimates",
        "",
        f"- `plugin_linear_sqrt` ({R['plugin_linear_sqrt']['n_rows']:,} rows): "
        f"gamma = {pl_e['gamma']:.3e} ± {pl_s['gamma']:.1e}, eta = {pl_e['eta']:.3e} ± {pl_s['eta']:.1e}, "
        f"sigma = {pl_e['sigma']:.4f} ± {pl_s['sigma']:.1e}.",
        f"- `plugin_power` ({R['plugin_power']['n_fit']:,} non-zero rows): "
        f"gamma = {pp_e['gamma']:.3e} ± {pp_s['gamma']:.1e}, c = {pp_e['c']:.5f} ± {pp_s['c']:.1e}, "
        f"p = {pp_e['p']:.4f} ± {pp_s['p']:.4f}, fill_noise = {pp_e['fill_noise']:.4f} ± {pp_s['fill_noise']:.1e}, "
        f"sigma = {pp_e['sigma']:.4f} ± {pp_s['sigma']:.1e}.",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(L))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--generations", type=int, default=300)
    ap.add_argument("--n-eval", type=int, default=N_EVAL)
    ap.add_argument("--out", default=str(OUT), help="output dir (change only for smoke tests)")
    ap.add_argument("--report-only", action="store_true", help="rebuild results.md and plots from results.json")
    args = ap.parse_args()
    forbidden = {Path(d).resolve() for d in ("results", "results_v2", "site")}
    out_resolved = Path(args.out).resolve()
    if any(out_resolved.is_relative_to(d) for d in forbidden):
        ap.error("--out must not be inside results/, results_v2/ or site/")
    set_out(args.out)
    if args.report_only:
        R = json.loads((OUT / "results.json").read_text())
        plots(R)
        write_markdown(R)
        return

    torch.set_num_threads(1)
    for d in (OUT, MODELS, CTRLS):
        d.mkdir(parents=True, exist_ok=True)
    G, n_eval, t0 = args.generations, args.n_eval, time.time()
    buf = pd.read_parquet(BUFFER)
    bench = benchmarks(
        P, seed=EVAL_TRUE, n_paths=n_eval, buffer=buf, impact=IMPACT, fill_noise=FILL_NOISE, c=C, intraday=INTRADAY
    )
    plug_lin = plugin_linear_sqrt(buf, P)
    plug_pow = plugin_power(buf, P)

    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
        real_futs = {f"c_real_s{s}": pool.submit(ctrl_job, c_real_spec(s, G), str(OUT), n_eval) for s in SEEDS}
        fit_futs = [pool.submit(fit_job, s, str(OUT)) for s in SEEDS]
        fits = [f.result() for f in fit_futs]
        print(f"[fits] {[(f['seed'], round(f['sigma'], 4)) for f in fits]}", flush=True)
        dream_futs = {f"dream_s{s}": pool.submit(ctrl_job, dream_spec(s, G, fits[i]), str(OUT), n_eval) for i, s in enumerate(SEEDS)}
        ctrls = {k: f.result() for k, f in (real_futs | dream_futs).items()}

    R = compute(fits, ctrls, bench, plug_lin, plug_pow, buf, G, seeds=SEEDS, n_eval=n_eval)
    R["impact_curves"], R["zero_trade"] = run_diagnostics(fits, buf)
    R["wall_seconds"] = time.time() - t0
    R = json.loads(json.dumps(R, default=float))
    (OUT / "results.json").write_text(json.dumps(R, indent=1))
    plots(R)
    write_markdown(R)
    print(f"done in {R['wall_seconds'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
