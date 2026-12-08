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

  root.LWM_PLACEHOLDER = {
    placeholder: true,
    source: "placeholder: invented numbers, not project results",
    max_tried_pct: 10,
    buffer_trades: trades,
    impact: impact,
    optimum: 33500,
    c_real: 34000,
    temperatures: [
      { temperature: 0.1, dream: 26000, real: 60000 },
      { temperature: 0.5, dream: 32000, real: 35000 },
      { temperature: 1.0, dream: 35500, real: 35500 },
      { temperature: 1.5, dream: 38000, real: 37000 }
    ].map(function (t) {
      t.world_model = t.real - 34000;
      t.optimiser = 34000 - 33500;
      return t;
    })
  };
})(this);
