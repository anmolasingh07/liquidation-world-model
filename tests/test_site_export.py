"""site/export_results.py maps the v1 and v2 experiment results onto the site's data format."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("export_results", Path(__file__).resolve().parent.parent / "site" / "export_results.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

H = [100_000.0, 50_000.0, 0.0]


def row(dream, real):
    return {"dream": dream, "real": real, "world_model": real - 100.0, "optimiser": 100.0}


def fake_v1():
    real = {"variance_T1.0": [10.0, 11.0, 12.0, 13.0, 14.0], "epistemic_T1.0": [20.0, 21.0, 22.0, 23.0, 30.0],
            "m_all_epistemic_T1.0": [25.0, 20.0, 23.0, 22.0, 31.0]}
    return {
        "done_audit": {"done_false": {"n_frac_max": 0.1}},
        "plot_data": {
            "buffer_scatter": {"rows": {"n_frac": [0.05, 0.3], "fill_minus_mid": [-0.1, -0.6], "dS": [-0.01, -0.07], "done": [False, True]}},
            "impact_curves": {"m_main": {"n_shares": [0, 50_000], "temporary_learned": [0, 1], "permanent_learned": [0, 0.1]}},
        },
        "step1": {"slopes": {"eta_0_10": 2e-5, "gamma_0_10": 1e-6}, "sigma": {"total": 0.5}, "rows": 38_000},
        "boot_se": {"m_main": {"eta_0_10": 1e-8, "gamma_0_10": 2e-6}},
        "bench": {"ac": {"objective": 9.0}},
        "c_real": {"objective": 9.5},
        "step2": {"1.0": row(1.0, 10.0)},
        "step2_epistemic": {"1.0": row(2.0, 20.0)},
        "step4": {"0.0": row(1.0, 10.0), "0.5": row(3.0, 15.0)},
        "step5": [{"round": 1, "b05": {"real": 16.0}}],
        "controllers": {"dream_T1.0": {"holdings": H}, "epi_T1.0": {"holdings": H}},
        "seed_study": {"real": real, "c_real": [9.0, 9.0, 9.0, 9.0, 9.0], "gaps": {"loop_round0": [6.0, 6.0, 6.0, 6.0, 6.0]}},
    }


def fake_v2():
    return {
        "buffer": {"rows": 500_000},
        "bench": {"ac": {"objective": 9.0}, "plugin_ac": {"objective": 9.25}},
        "plugin_ac": {"holdings": H},
        "c_real": {"per_seed": [9.0, 9.0, 9.0, 9.0, 9.0]},
        "dream": {"per_seed": [19.0, 20.0, 21.0, 22.0, 23.0], "dream_objective": [1.0, 2.0, 3.0, 4.0, 5.0]},
        "world_model_gap": {"se": 0.7},
        "v1_gap": {"se": 1.8},
        "tests": [{"test": "dream - plug-in AC", "diff": 11.75, "se": 0.7}],
        "controllers": {"dream_s%d" % s: {"holdings": [100_000.0, 40_000.0 + 1000 * s, 0.0]} for s in range(5)},
    }


def test_v1_mapping():
    out = ex.build(fake_v1())
    assert out["max_tried_pct"] == pytest.approx(10)
    assert out["buffer_trades"] == {"trade_pct": [5.0], "fill_drop": [0.1], "price_drop": [0.01]}
    assert out["impact"]["trade_pct"] == [0, 50]
    assert out["wobble_dial"][0]["seeds"] == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert out["wobble_dial"][0]["real_range"] == [10.0, 14.0]
    assert out["penalty"][1]["seeds"] == [15.0] * 5
    assert out["learned"]["gamma"]["range"] == pytest.approx([-3e-6, 5e-6])
    assert [r["round"] for r in out["learning_loop"]] == [0, 1]
    assert out["all_trades"]["base"]["real"] == 20.0
    assert "second_try" not in out


def test_v2_mapping():
    out = ex.build(fake_v1(), fake_v2())
    first, second, formula = out["second_try"]
    assert first["real"] == pytest.approx(23.2) and first["dream_seed0_only"]
    assert max(first["gaps"]) == pytest.approx(21.0) and max(second["gaps"]) == pytest.approx(14.0)
    assert second["world_model"] == pytest.approx(12.0) and second["gap_se"] == 0.7
    assert second["dream"] == pytest.approx(3.0) and second["optimiser"] == pytest.approx(0.0)
    assert second["holdings"][1] == pytest.approx(42_000) and second["holdings_range"][1][1] == 44_000
    assert formula["formula"] and formula["gap"] == pytest.approx(0.25)
    json.dumps(out)
