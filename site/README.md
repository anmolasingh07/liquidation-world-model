# Explainer site

Open `index.html` by double-clicking it. No build step; Chart.js and fonts load from CDNs.

- `js/ac.js` mirrors `ac.py` (Almgren-Chriss) and `market.py` defaults; `tests/test_site_ac.py` checks it against Python.
- Chapters 1-3 are computed live in the browser.
- Chapters 4-8 read `data/results.json` (and `data/results.js` when opened from disk). Both are generated from the experiment results by `python site/export_results.py [results/results.json] [results_v2/results.json]`. Without them the page shows invented, clearly labelled placeholder data from `js/placeholder.js`.

## `data/results.json`

```json
{
  "max_tried_pct": 10,
  "buffer_trades": { "trade_pct": [], "fill_drop": [], "price_drop": [] },
  "impact": { "trade_pct": [0, 1, "... 50"], "temporary_learned": [], "permanent_learned": [] },
  "optimum": 34393.7,
  "c_real": 34597.0,
  "wobble_dial": [{ "dial": 0.1, "dream": 0, "real": 0, "real_range": [0, 0], "world_model": 0, "optimiser": 0 }],
  "doubt_dial":  [{ "dial": 1, "dream": 0, "real": 0, "real_range": [0, 0], "world_model": 0, "optimiser": 0 }],
  "penalty":     [{ "beta": 0, "dial": 1.0, "dream": 0, "real": 0, "real_range": [0, 0], "world_model": 0, "optimiser": 0 }],
  "learned": { "sigma": { "learned": 0.5, "range": [0, 0] }, "eta": { "learned": 2e-5, "range": [0, 0] }, "gamma": { "learned": 2.5e-6, "range": [0, 0] } },
  "learning_loop": [{ "round": 0, "real": 0, "seeds": [], "real_range": [0, 0] }],
  "all_trades": { "real": 0, "seeds": [], "real_range": [0, 0], "base": { "real": 0, "seeds": [], "real_range": [0, 0] } },
  "second_try": [
    { "try": "first try", "dream": 0, "real": 0, "seeds": [], "real_range": [0, 0], "gaps": [], "world_model": 0, "gap_se": 0, "optimiser": 0, "holdings": [] },
    { "try": "second try", "...": "same fields" },
    { "try": "textbook formula", "formula": true, "dream": null, "real": 0, "gap": 0, "holdings": [] }
  ],
  "second_try_info": { "rows_first": 0, "rows_second": 0 }
}
```

- `max_tried_pct`: largest sale the apprentice trained on, as a percent of `X`. With the random collector (`max_frac = 0.10`) and `done == False` rows this is 10; the forced final-turn sales are larger but are `done == True` rows.
- `buffer_trades`: the rows the world model was fit on (a sample is fine). `trade_pct = 100 * n_shares / X`, `fill_drop = S_prev - fill_price`, `price_drop = -dS`.
- `impact`: the world model's mean prediction at the start of a day (obs `[1, 1, 0]`, `S_prev = S0`), for sales of 0 to 50 percent of `X`. `temporary_learned = S0 - fill_price`, `permanent_learned = -dS`.
- `optimum`: real-market objective of the Almgren-Chriss plan. `c_real`: objective of the controller trained in the real market.
- `wobble_dial`: one entry per dream temperature (`dial`; the dial scales the dream's price wobble). `doubt_dial`: one entry per ensemble-disagreement scale (`dial`; each dream day follows one random ensemble member, with its disagreement exaggerated by the dial). `penalty`: one entry per disagreement-penalty `beta` (0, 0.5, 2). Each entry has the dream and real objectives of the dream-trained controller, `real_range` = `[min, max]` of the real objective across the 5 training runs (optional; drawn as a faint range on the real bar), and the gap split `world_model = real - c_real`, `optimiser = c_real - optimum`. Optional per entry: `holdings` (shares still held after each of the N+1 turns, drawn under chapter 6's bars against the live Almgren-Chriss plan) and `holdings_range` (`[low list, high list]` across the 5 runs). Groups that are missing or empty are left out of chapters 6 and 7; if all three are missing, those chapters fall back to labelled placeholder data.
- `learned`: what the apprentice ensemble learned (`sigma`, `eta`, `gamma`, each with `learned` and the optional `range` across the 5 apprentices); chapter 5's card compares them with `market.py`'s true values. Missing parameters are left out.
- `learning_loop`: real cost per round of the collect-and-retrain loop (`step5`); `all_trades`: real cost of the trader whose apprentice also trained on `done == True` rows (`step6.m_all`). Chapter 7's "honest unknowns" compares both with the `wobble_dial` entry at dial 1.
- `seeds` (optional, any entry with `real_range`): the real objective of each of the 5 training runs, drawn as dots on the range.
- `second_try`: v1 vs v2 vs plug-in Almgren-Chriss, shown as the "first vs second try" group in chapters 6-7 and the "What the second try showed" section of chapter 8. Real objectives and gaps are means over the 5 seeds; `gap_se` is the standard error of the mean gap.

### Where each field comes from

| site field | v1 `results/results.json` | v2 `results_v2/results.json` |
|---|---|---|
| `max_tried_pct` | `100 * done_audit.done_false.n_frac_max` | |
| `buffer_trades` | `plot_data.buffer_scatter.rows` where `done == False` | |
| `impact` | `plot_data.impact_curves.m_main` | |
| `optimum`, `c_real` | `bench.ac.objective`, `c_real.objective` | |
| `wobble_dial`, `doubt_dial`, `penalty` | `step2`, `step2_epistemic`, `step4`; holdings from `controllers`; `seeds` from `seed_study.real` (`variance_T*`, `epistemic_T*`, `loop_round0`) | |
| `learned` | `step1.slopes.*_0_10` and `step1.sigma.total`; range is ±2 `boot_se.m_main` (`learned_range: "2se"`) | |
| `learning_loop` | round 0 `step4["0.5"]`, rounds 1-3 `step5[].b05`; `seeds` from `seed_study.real.loop_round*` | |
| `all_trades` | `seed_study.real.m_all_epistemic_T1.0`, `base` = `epistemic_T1.0` | |
| `second_try[0]` (first try) | real `seed_study.real.epistemic_T1.0`, dream `step2_epistemic["1.0"].dream` (seed 0 only), holdings `controllers.epi_T1.0` | `gap_se` = `v1_gap.se`; `gaps` use `c_real.per_seed` |
| `second_try[1]` (second try) | | real `dream.per_seed`, dream mean of `dream.dream_objective`, `gaps` vs `c_real.per_seed`, `gap_se` = `world_model_gap.se`, holdings mean/range of `controllers.dream_s*` |
| `second_try[2]` (textbook formula) | | `bench.plugin_ac.objective`, holdings `plugin_ac.holdings` |

Opened from disk, browsers block `fetch`, so the page also accepts `data/results.js` containing `window.LWM_RESULTS = { ... };` with the same object.
