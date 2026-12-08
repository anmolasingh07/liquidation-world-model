"""Build site/data/results.json (and results.js for file://) from the experiment results.

Usage: python site/export_results.py [results/results.json] [results_v2/results.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

from market import MarketParams

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "data"


def _seeds(vals):
    vals = [float(v) for v in vals]
    return {"seeds": vals, "real_range": [min(vals), max(vals)]}


def _row(key, k, v, holdings, seeds):
    r = {key: float(k), **{f: float(v[f]) for f in ("dream", "real", "world_model", "optimiser")}}
    if holdings is not None:
        r["holdings"] = holdings
    if seeds is not None:
        r.update(_seeds(seeds))
    return r


def map_v1(v1, P):
    ss = v1.get("seed_study", {})
    real = dict(ss.get("real", {}))
    c_seeds = ss.get("c_real", [])
    for k, g in ss.get("gaps", {}).items():
        real.setdefault(k, [a + b for a, b in zip(g, c_seeds)])
    ctl = v1.get("controllers", {})

    def hold(name):
        return ctl.get(name, {}).get("holdings")

    rows = v1["plot_data"]["buffer_scatter"]["rows"]
    keep = [i for i, d in enumerate(rows["done"]) if not d]
    ic = v1["plot_data"]["impact_curves"]["m_main"]
    sl, se = v1["step1"]["slopes"], v1.get("boot_se", {}).get("m_main", {})

    def learned(k):
        out = {"learned": sl[k + "_0_10"]}
        if k + "_0_10" in se:
            out["range"] = [sl[k + "_0_10"] - 2 * se[k + "_0_10"], sl[k + "_0_10"] + 2 * se[k + "_0_10"]]
        return out

    out = {
        "max_tried_pct": 100 * v1["done_audit"]["done_false"]["n_frac_max"],
        "buffer_trades": {
            "trade_pct": [round(100 * rows["n_frac"][i], 3) for i in keep],
            "fill_drop": [round(-rows["fill_minus_mid"][i], 5) for i in keep],
            "price_drop": [round(-rows["dS"][i], 5) for i in keep],
        },
        "impact": {
            "trade_pct": [100 * n / P.X for n in ic["n_shares"]],
            "temporary_learned": ic["temporary_learned"],
            "permanent_learned": ic["permanent_learned"],
        },
        "optimum": v1["bench"]["ac"]["objective"],
        "c_real": v1["c_real"]["objective"],
        "wobble_dial": [_row("dial", k, v, hold("dream_T" + k), real.get("variance_T" + k)) for k, v in v1["step2"].items()],
        "doubt_dial": [_row("dial", k, v, hold("epi_T" + k), real.get("epistemic_T" + k)) for k, v in v1["step2_epistemic"].items()],
        "penalty": [{**_row("beta", k, v, hold("pen_beta" + k), real.get({"0.0": "variance_T1.0", "0.5": "loop_round0"}.get(k))), "dial": 1.0}
                    for k, v in v1["step4"].items()],
        "learned": {"sigma": {"learned": v1["step1"]["sigma"]["total"]}, "eta": learned("eta"), "gamma": learned("gamma")},
        "learned_range": "2se",
    }
    loop = [{"round": 0, "real": v1["step4"]["0.5"]["real"]}] + [{"round": r["round"], "real": r["b05"]["real"]} for r in v1["step5"]]
    for r in loop:
        s = real.get("loop_round%d" % r["round"])
        if s:
            r.update(_seeds(s))
    out["learning_loop"] = loop
    usual, allt = real.get("epistemic_T1.0"), real.get("m_all_epistemic_T1.0")
    if usual and allt:
        out["all_trades"] = {"real": allt[0], **_seeds(allt), "base": {"real": usual[0], **_seeds(usual)}}
    return out


def map_v2(v1, v2):
    """First try vs second try (more varied practice data) vs the textbook formula with learned numbers."""
    opt = v2["bench"]["ac"]["objective"]
    c = np.array(v2["c_real"]["per_seed"])
    first = np.array(v1["seed_study"]["real"]["epistemic_T1.0"])
    second = np.array(v2["dream"]["per_seed"])
    ctl = v2["controllers"]
    h2 = np.array([ctl["dream_s%d" % s]["holdings"] for s in range(len(second))])

    def row(name, real, dream, gap_se, holdings, **extra):
        return {"try": name, "dream": dream, "real": float(real.mean()), **_seeds(real),
                "world_model": float((real - c).mean()), "gaps": (real - c).tolist(), "gap_se": gap_se, "optimiser": float(c.mean() - opt),
                "holdings": holdings, **extra}

    plug = v2["bench"]["plugin_ac"]["objective"]
    return {
        "second_try": [
            row("first try", first, v1["step2_epistemic"]["1.0"]["dream"], v2["v1_gap"]["se"],
                v1["controllers"]["epi_T1.0"]["holdings"], dream_seed0_only=True),
            row("second try", second, float(np.mean(v2["dream"]["dream_objective"])), v2["world_model_gap"]["se"],
                h2.mean(0).tolist(), holdings_range=[h2.min(0).tolist(), h2.max(0).tolist()]),
            {"try": "textbook formula", "formula": True, "dream": None, "real": plug, "world_model": None,
             "optimiser": None, "gap": plug - opt, "holdings": v2["plugin_ac"]["holdings"]},
        ],
        "second_try_info": {
            "rows_first": v1["step1"]["rows"], "rows_second": v2["buffer"]["rows"],
            "formula_beats_dream": {t: next(x for x in v2["tests"] if x["test"].startswith("dream - plug-in"))[t] for t in ("diff", "se")},
        },
    }


def build(v1, v2=None):
    P = MarketParams()
    out = map_v1(v1, P)
    if v2 is not None:
        out.update(map_v2(v1, v2))
    return out


def main(argv):
    p1 = Path(argv[1]) if len(argv) > 1 else ROOT / "results" / "results.json"
    p2 = Path(argv[2]) if len(argv) > 2 else ROOT / "results_v2" / "results.json"
    out = build(json.loads(p1.read_text()), json.loads(p2.read_text()) if p2.exists() else None)
    OUT.mkdir(exist_ok=True)
    text = json.dumps(out, separators=(",", ":"))
    (OUT / "results.json").write_text(text + "\n")
    (OUT / "results.js").write_text("window.LWM_RESULTS = " + text + ";\n")


if __name__ == "__main__":
    main(sys.argv)
