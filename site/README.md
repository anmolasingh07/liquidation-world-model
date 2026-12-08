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
  "temperatures": [
    { "temperature": 0.1, "dream": 0, "real": 0, "world_model": 0, "optimiser": 0 }
  ]
}
```

- `max_tried_pct`: largest sale the practice data was allowed to try, as a percent of `X` (the collector's `max_frac`).
- `buffer_trades`: one entry per buffer row (a sample is fine). `trade_pct = 100 * n_shares / X`, `fill_drop = S_prev - fill_price`, `price_drop = -dS`.
- `impact`: the world model's mean prediction at the start of a day (`S_prev = S0`), for sales of 0 to 50 percent of `X`. `temporary_learned = S0 - fill_price`, `permanent_learned = -dS`.
- `optimum`: real-market objective of the Almgren-Chriss plan. `c_real`: objective of the controller trained in the real market.
- `temperatures`: per dream temperature, the dream and real objectives of the dream-trained controller and the gap split `world_model = real - c_real`, `optimiser = c_real - optimum`.

Opened from disk, browsers block `fetch`, so the page also accepts `data/results.js` containing `window.LWM_RESULTS = { ... };` with the same object.
