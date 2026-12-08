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

  // Gap split: world_model = real - c_real, optimiser = c_real - optimum.
  function robots(key, rows) {
    return rows.map(function (r) {
      var o = { dream: r[1], real: r[2], real_range: [r[2] - r[3], r[2] + r[3]], world_model: r[2] - 34000, optimiser: 34000 - 33500 };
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
    // [dial or beta, dream score, real score, half-width of the range across 5 practice runs]
    wobble_dial: robots("dial", [[0.1, 26000, 60000, 6000], [0.5, 32000, 35000, 900], [1.0, 35500, 35500, 700], [1.5, 38000, 37000, 1100]]),
    doubt_dial: robots("dial", [[1, 35500, 35500, 700], [2, 36800, 35100, 600], [4, 38200, 35900, 900]]),
    penalty: robots("beta", [[0, 35500, 35500, 700], [0.5, 37000, 34900, 500], [2, 38500, 35600, 800]])
  };
})(this);
