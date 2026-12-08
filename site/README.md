# Explainer site

Open `index.html` by double-clicking it. No build step; Chart.js and fonts load from CDNs.

- `js/ac.js` mirrors `ac.py` (Almgren-Chriss) and `market.py` defaults; `tests/test_site_ac.py` checks it against Python.
- Chapters 1-3 are computed live in the browser.
- Chapters 4-7 read `data/results.json`. Until it exists they show invented, clearly labelled placeholder data from `js/placeholder.js`.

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
  "learning_loop": [{ "round": 1, "real": 0, "real_range": [0, 0] }],
  "all_trades": { "real": 0, "real_range": [0, 0] }
}
```

- `max_tried_pct`: largest sale the apprentice trained on, as a percent of `X`. With the random collector (`max_frac = 0.10`) and `done == False` rows this is 10; the forced final-turn sales are larger but are `done == True` rows.
- `buffer_trades`: the rows the world model was fit on (a sample is fine). `trade_pct = 100 * n_shares / X`, `fill_drop = S_prev - fill_price`, `price_drop = -dS`.
- `impact`: the world model's mean prediction at the start of a day (obs `[1, 1, 0]`, `S_prev = S0`), for sales of 0 to 50 percent of `X`. `temporary_learned = S0 - fill_price`, `permanent_learned = -dS`.
- `optimum`: real-market objective of the Almgren-Chriss plan. `c_real`: objective of the controller trained in the real market.
- `wobble_dial`: one entry per dream temperature (`dial`; the dial scales the dream's price wobble). `doubt_dial`: one entry per ensemble-disagreement scale (`dial`; each dream day follows one random ensemble member, with its disagreement exaggerated by the dial). `penalty`: one entry per disagreement-penalty `beta` (0, 0.5, 2). Each entry has the dream and real objectives of the dream-trained controller, `real_range` = `[min, max]` of the real objective across the 5 training runs (optional; drawn as a faint range on the real bar), and the gap split `world_model = real - c_real`, `optimiser = c_real - optimum`. Optional per entry: `holdings` (shares still held after each of the N+1 turns, drawn under chapter 6's bars against the live Almgren-Chriss plan), `holdings_range` (`[low list, high list]` across the 5 runs) and `max_trade_pct` (biggest single sale; derived from `holdings` if absent). Groups that are missing or empty are left out of chapters 6 and 7; if all three are missing, those chapters fall back to labelled placeholder data.
- `learned`: what the apprentice ensemble learned (`sigma`, `eta`, `gamma`, each with `learned` and the optional `range` across the 5 apprentices); chapter 5's card compares them with `market.py`'s true values. Missing parameters are left out.
- `learning_loop`: real cost per round of the collect-and-retrain loop (`step5`); `all_trades`: real cost of the trader whose apprentice also trained on `done == True` rows (`step6.m_all`). Chapter 7's "honest unknowns" compares both with the `wobble_dial` entry at dial 1.
- From `results/results.json` of the experiment branch: `optimum = bench.ac.objective`, `c_real = c_real.objective`, `step2` gives `wobble_dial` per temperature (holdings from `controllers.dream_T<dial>.holdings`) and `step4` gives `penalty` per beta.

Opened from disk, browsers block `fetch`, so the page also accepts `data/results.js` containing `window.LWM_RESULTS = { ... };` with the same object.
