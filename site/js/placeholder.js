/* PLACEHOLDER results for chapters 4-7, used only until site/data/results.json exists.
   These numbers are invented for layout and are labelled "placeholder" on the page.
   Same shape as results.json (see site/README.md). */
(function (root) {
  "use strict";
  var P = root.AC.params();
  var seed = 12345;
  function rand() { seed = (seed * 1664525 + 1013904223) % 4294967296; return seed / 4294967296; }
  function normal() { return Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand()); }

  var trades = { trade_pct: [], fill_drop: [], price_drop: [] };
  for (var i = 0; i < 1500; i++) {
    var n = Math.pow(rand(), 1.6) * 0.1 * P.X;
    trades.trade_pct.push(100 * n / P.X);
    trades.fill_drop.push(P.eta * n / P.tau);
    trades.price_drop.push(P.gamma * n + P.sigma * Math.sqrt(P.tau) * normal());
  }

  var impact = { trade_pct: [], temporary_learned: [], permanent_learned: [] };
  for (var k = 0; k <= 50; k++) {
    var m = k / 100 * P.X, beyond = Math.max(0, (k - 10) / 40);
    impact.trade_pct.push(k);
    impact.temporary_learned.push(P.eta * m / P.tau * (1 - 0.3 * beyond * beyond));
    impact.permanent_learned.push(P.gamma * m * (0.85 - 0.45 * beyond));
  }

  // Shares still held after each turn, shaped so that `half` of them are left halfway through the day.
  function held(half) {
    var p = Math.log(1 - half) / Math.log(0.5), x = [], lo = [], hi = [];
    for (var j = 0; j <= P.N; j++) {
      var v = P.X * (1 - Math.pow(j / P.N, p)), w = 3000 * Math.sin(Math.PI * j / P.N);
      x.push(v); lo.push(Math.max(0, v - w)); hi.push(Math.min(P.X, v + w));
    }
    return { x: x, range: [lo, hi] };
  }

  // Gap split: world_model = real - c_real, optimiser = c_real - optimum.
  function robots(key, rows) {
    return rows.map(function (r) {
      var h = held(r[4]);
      var o = { dream: r[1], real: r[2], real_range: [r[2] - r[3], r[2] + r[3]], world_model: r[2] - 34000, optimiser: 34000 - 33500,
                holdings: h.x, holdings_range: h.range };
      o[key] = r[0];
      if (key === "beta") o.dial = 1.0;
      return o;
    });
  }

  root.LWM_PLACEHOLDER = {
    placeholder: true,
    source: "placeholder: invented numbers, not project results",
    max_tried_pct: 10,
    buffer_trades: trades,
    impact: impact,
    optimum: 33500,
    c_real: 34000,
    // [dial or beta, dream score, real score, half-width of the range across 5 practice runs, share left halfway]
    wobble_dial: robots("dial", [[0.1, 26000, 60000, 6000, 0.95], [0.5, 32000, 35000, 900, 0.55], [1.0, 35500, 35500, 700, 0.36], [1.5, 38000, 37000, 1100, 0.22]]),
    doubt_dial: robots("dial", [[1, 35500, 35500, 700, 0.36], [2, 36800, 35100, 600, 0.33], [4, 38200, 35900, 900, 0.27]]),
    penalty: robots("beta", [[0, 35500, 35500, 700, 0.36], [0.5, 37000, 34900, 500, 0.31], [2, 38500, 35600, 800, 0.26]]),
    // What the 5 apprentices learned: sigma (price wobble), eta (instant selling cost), gamma (lasting price drop).
    learned: {
      sigma: { learned: 0.497, range: [0.489, 0.506] },
      eta: { learned: 1.99e-5, range: [1.96e-5, 2.02e-5] },
      gamma: { learned: 1.0e-6, range: [-1.4e-6, 3.5e-6] }
    },
    learning_loop: [
      { round: 0, real: 36000, real_range: [35300, 36800] },
      { round: 1, real: 40200, real_range: [38900, 41600] },
      { round: 2, real: 35800, real_range: [35000, 36700] },
      { round: 3, real: 36300, real_range: [35400, 37300] }
    ],
    all_trades: { real: 37700, real_range: [36600, 38900], base: { real: 35500, real_range: [34800, 36200] } },
    // First try vs second try (more varied practice data) vs the textbook formula fed the learned numbers.
    second_try: [
      { try: "first try", dream: 35500, real: 34700, seeds: [34300, 34400, 34500, 34600, 35700], real_range: [34300, 35700],
        gaps: [300, 400, 500, 600, 1700], world_model: 700, gap_se: 250, optimiser: 500, holdings: held(0.36).x, dream_seed0_only: true },
      { try: "second try", dream: 33000, real: 34300, seeds: [34200, 34250, 34300, 34350, 34400], real_range: [34200, 34400],
        gaps: [200, 250, 300, 350, 400], world_model: 300, gap_se: 40, optimiser: 500, holdings: held(0.31).x, holdings_range: held(0.31).range },
      { try: "textbook formula", formula: true, dream: null, real: 33510, world_model: null, optimiser: null, gap: 10, holdings: held(0.29).x }
    ],
    second_try_info: { rows_first: 38000, rows_second: 500000 }
  };
})(this);
