"""Unit tests for run_v3.py."""

from __future__ import annotations

import re
import subprocess
import sys

import numpy as np
import pytest

import ac
import ac_sqrt
import run_v3
from collect import RandomPolicy, rollout
from market import SQRT_C, SQRT_FILL_NOISE, MarketParams, sqrt_market, volume_profile
from world_model import Ensemble


def test_capture_endpoints_and_intermediate():
    assert run_v3.capture(100.0, twap=200.0, opt=100.0) == pytest.approx(1.0)
    assert run_v3.capture(200.0, twap=200.0, opt=100.0) == pytest.approx(0.0)
    assert run_v3.capture(125.0, twap=200.0, opt=100.0) == pytest.approx(0.75)


def test_paired_2se():
    a = [100.0, 102.0, 98.0, 101.0, 99.0]
    b = [120.0, 121.0, 119.0, 120.5, 119.5]
    res = run_v3.paired(a, b, "a - b")
    assert res["diff"] == pytest.approx(-20.0)
    assert res["n"] == 5
    assert res["significant_2se"] is True

    same = run_v3.paired(a, [100.1, 101.9, 98.2, 100.8, 99.1], "near")
    assert same["significant_2se"] is False


def test_impact_curves_and_zero_trade_grid():
    p = MarketParams()
    m = sqrt_market(p, seed=0, intraday=run_v3.INTRADAY)
    df = rollout(RandomPolicy(p, seed=1, max_frac=0.45, sizing="uniform"), m, n=10, source="random")
    ens = Ensemble(K=2, params=p, seed=0, hidden=8, n_layers=1, epochs=1, batch_size=64).fit(df)

    imp = run_v3.impact_curves_grid(ens)
    assert len(imp["n_frac"]) == run_v3.IMPACT_N_POINTS
    assert imp["n_frac"][0] == pytest.approx(0.0)
    assert imp["n_frac"][-1] == pytest.approx(0.45)
    assert set(imp["t_left"]) == {"1", "0.5", "0.05"}
    V = volume_profile(p.N, run_v3.INTRADAY)
    assert imp["t_left"]["1"]["V_k"] == pytest.approx(V[0])
    assert imp["t_left"]["0.5"]["V_k"] == pytest.approx(V[10])
    assert imp["t_left"]["0.05"]["V_k"] == pytest.approx(V[19])
    for entry in imp["t_left"].values():
        assert len(entry["temp_learned"]) == run_v3.IMPACT_N_POINTS
        assert np.all(np.isfinite(entry["temp_learned"]))
        assert np.all(np.isfinite(entry["perm_learned"]))

    zt = run_v3.zero_trade_grid(ens)
    assert np.asarray(zt["mean"]).shape == (run_v3.GRID, run_v3.GRID)
    assert zt["max_abs"] >= 0.0
    assert np.isfinite(zt["max_abs"])


def test_qualitative_verdict_has_no_numbers():
    R = {
        "tests": [
            {"test": "dream - plugin_linear_sqrt", "diff": -1000.0, "se": 50.0, "significant_2se": True},
            {"test": "dream - plugin_power", "diff": -300.0, "se": 50.0, "significant_2se": True},
            {"test": "dream - C_real (world_model gap)", "diff": 20.0, "se": 40.0, "significant_2se": False},
        ]
    }
    lines = run_v3._qualitative_verdict(R)
    text = "\n".join(lines)
    assert re.search(r"\d", text) is None, f"Qualitative verdict must contain no digits: {text}"
    assert "beats `plugin_linear_sqrt`" in text
    assert "beats `plugin_power`" in text
    assert "indistinguishable from zero" in text


@pytest.mark.parametrize("bad_dir", ["results", "results_v2", "site", "results/smoke", "results_v2/smoke", "site/smoke"])
def test_cli_refuses_protected_dirs(bad_dir):
    proc = subprocess.run(
        [sys.executable, "run_v3.py", "--out", bad_dir, "--report-only"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "must not be" in proc.stderr


def test_write_markdown_and_plots(tmp_path):
    p = MarketParams()
    opt_h = ac_sqrt.optimal_holdings(p, c=SQRT_C, fill_noise=SQRT_FILL_NOISE, intraday=run_v3.INTRADAY)
    twap_h = ac.twap_holdings(p)
    n_frac = np.linspace(0.0, run_v3.IMPACT_MAX_FRAC, run_v3.IMPACT_N_POINTS)
    n_shares = n_frac * p.X
    V = volume_profile(p.N, run_v3.INTRADAY)
    t_left_dict = {}
    for tl, idx in ((1.0, 0), (0.5, 10), (0.05, 19)):
        temp_true = (SQRT_C * np.sqrt(n_shares / V[idx])).tolist()
        perm_true = (p.gamma * n_shares).tolist()
        t_left_dict[f"{tl:g}"] = {
            "t_left_frac": tl,
            "step": idx + 1,
            "V_k": float(V[idx]),
            "temp_learned": temp_true,
            "temp_true": temp_true,
            "perm_learned": perm_true,
            "perm_true": perm_true,
            "temp_rmse": 0.0,
            "temp_max_abs": 0.0,
            "perm_rmse": 0.0,
            "perm_max_abs": 0.0,
        }

    seeds = [0, 1]
    R = {
        "seeds": seeds,
        "generations": 5,
        "n_eval": 100,
        "K": 5,
        "temperature": 1.0,
        "beta": 0.0,
        "mode": "epistemic",
        "market": {"impact": "sqrt", "intraday": 2.0, "fill_noise": 0.02, "c": SQRT_C},
        "eval_true_seed": 1,
        "eval_dream_seed": 2,
        "buffer": {"path": "data/buffer_sqrt.parquet", "sha256": "0" * 64, "rows": 100, "episodes": 50, "done_rows": 5},
        "bench": {
            "ac_sqrt": {"objective": 27000.0, "analytic": 27000.0},
            "twap": {"objective": 38000.0, "analytic": 38000.0},
            "plugin_linear_sqrt": {"objective": 29000.0, "analytic": 29000.0},
            "plugin_power": {"objective": 27700.0, "analytic": 27700.0},
        },
        "schedules": {
            "ac_sqrt": opt_h.tolist(),
            "twap": twap_h.tolist(),
            "plugin_linear_sqrt": opt_h.tolist(),
            "plugin_power": opt_h.tolist(),
        },
        "plugin_linear_sqrt": {
            "estimates": {"gamma": 2.5e-6, "eta": 8e-6, "sigma": 0.5},
            "se": {"gamma": 1e-7, "eta": 1e-7, "sigma": 1e-3},
            "n_rows": 100,
        },
        "plugin_power": {
            "estimates": {"gamma": 2.5e-6, "c": SQRT_C, "p": 0.5, "fill_noise": 0.02, "sigma": 0.5},
            "se": {"gamma": 1e-7, "c": 1e-5, "p": 1e-3, "fill_noise": 1e-3, "sigma": 1e-3},
            "n_rows": 100,
            "n_fit": 100,
        },
        "capture": {
            "ac_sqrt": 1.0,
            "twap": 0.0,
            "plugin_linear_sqrt": 0.818,
            "plugin_power": 0.936,
            "c_real": {"per_seed": [0.99, 0.98], "mean": 0.985, "se": 0.005, "n": 2},
            "dream": {"per_seed": [0.97, 0.96], "mean": 0.965, "se": 0.005, "n": 2},
        },
        "c_real": {"per_seed": [27100.0, 27200.0], "mean": 27150.0, "se": 50.0, "n": 2},
        "dream": {
            "per_seed": [27300.0, 27400.0],
            "mean": 27350.0,
            "se": 50.0,
            "n": 2,
            "dream_objective": [26900.0, 27000.0],
        },
        "world_model_gap": {"per_seed": [200.0, 200.0], "mean": 200.0, "se": 0.0, "n": 2, "zero_within_2se": False},
        "optimiser_gap": {"mean": 150.0, "se": 50.0, "n": 2},
        "tests": [
            {"test": "dream - plugin_linear_sqrt", "diff": -1650.0, "se": 50.0, "per_seed": [-1700.0, -1600.0], "significant_2se": True},
            {"test": "dream - plugin_power", "diff": -350.0, "se": 50.0, "per_seed": [-400.0, -300.0], "significant_2se": True},
            {"test": "dream - C_real (world_model gap)", "diff": 200.0, "se": 0.0, "per_seed": [200.0, 200.0], "significant_2se": True},
        ],
        "controllers": {
            f"{prefix}_s{s}": {"holdings": opt_h.tolist(), "analytic": 27100.0}
            for prefix in ("c_real", "dream")
            for s in seeds
        },
        "impact_curves": {
            "n_frac": n_frac.tolist(),
            "models": {f"v3_s{s}": {"n_frac": n_frac.tolist(), "t_left": t_left_dict} for s in seeds},
        },
        "zero_trade": {
            "models": {
                f"v3_s{s}": {
                    "t_left_frac": ((p.N - np.arange(run_v3.GRID)) / p.N).tolist(),
                    "x_left_frac": ((np.arange(run_v3.GRID) + 0.5) / run_v3.GRID).tolist(),
                    "mean": np.zeros((run_v3.GRID, run_v3.GRID)).tolist(),
                    "max_abs": 1e-3,
                    "argmax": {"t_left_frac": 0.05, "x_left_frac": 0.975},
                    "mean_abs": 5e-4,
                    "max_abs_member": 2e-3,
                }
                for s in seeds
            },
            "sigma_true": p.sigma,
        },
    }
    prev_out = run_v3.OUT
    try:
        run_v3.set_out(str(tmp_path))
        run_v3.plots(R)
        run_v3.write_markdown(R)
    finally:
        run_v3.set_out(str(prev_out))

    assert (tmp_path / "schedules.png").exists()
    assert (tmp_path / "impact_curves.png").exists()
    assert (tmp_path / "zero_trade_dS.png").exists()
    md = (tmp_path / "results.md").read_text()
    assert md.startswith("# v3 results\n\n## Headline\n")
    headline_section = md.split("## Setup")[0]
    assert re.search(r"\d", headline_section.replace("v3", "")) is None


def test_ctrl_job_cache_checks_n_eval(tmp_path):
    (tmp_path / "controllers").mkdir()
    spec = run_v3.c_real_spec(0, G=1)
    prev_out = run_v3.OUT
    try:
        r1 = run_v3.ctrl_job(spec, str(tmp_path), n_eval=10)
        assert r1["n_eval"] == 10
        # Same n_eval hits cache
        r1_cached = run_v3.ctrl_job(spec, str(tmp_path), n_eval=10)
        assert r1_cached["real"]["objective"] == r1["real"]["objective"]
        # Different n_eval recomputes with the new path count
        r2 = run_v3.ctrl_job(spec, str(tmp_path), n_eval=50)
        assert r2["n_eval"] == 50
        assert r2["real"]["objective"] != r1["real"]["objective"]
    finally:
        run_v3.set_out(str(prev_out))

