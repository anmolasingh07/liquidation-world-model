/* Almgren-Chriss model in plain JS, mirroring market.py (MarketParams) and ac.py.
   Works in the browser (window.AC) and in Node (module.exports) so tests can compare it with Python. */
(function (root) {
  "use strict";

  // Same defaults as market.MarketParams.
  var DEFAULTS = {
    X: 100000, N: 20, tau: 1.0, S0: 100.0,
    sigma: 0.5, gamma: 2.5e-6, eta: 2e-5, lam: 1e-6
  };

  function params(overrides) {
    var p = {};
    for (var k in DEFAULTS) p[k] = DEFAULTS[k];
    for (var j in overrides || {}) p[j] = overrides[j];
    if (!(etaTilde(p) > 0)) throw new Error("eta_tilde = eta - gamma*tau/2 must be positive");
    return p;
  }

  function etaTilde(p) { return p.eta - p.gamma * p.tau / 2; }

  function T(p) { return p.N * p.tau; }

  function kappa(p) {
    return Math.acosh(1 + p.lam * p.sigma * p.sigma * p.tau * p.tau / (2 * etaTilde(p))) / p.tau;
  }

  function twapHoldings(p) {
    var x = [];
    for (var j = 0; j <= p.N; j++) x.push(p.X * (1 - j / p.N));
    return x;
  }

  // x_j = X sinh(kappa (T - t_j)) / sinh(kappa T), written with decaying exponentials like ac.py.
  function optimalHoldings(p) {
    var k = kappa(p), TT = T(p);
    if (k * TT < 1e-8) return twapHoldings(p);
    var x = [];
    for (var j = 0; j <= p.N; j++) {
      var t = j * p.tau;
      x.push(p.X * Math.exp(-k * t) * -Math.expm1(-2 * k * (TT - t)) / -Math.expm1(-2 * k * TT));
    }
    x[p.N] = 0;
    return x;
  }

  function trades(x) {
    var n = [];
    for (var k = 1; k < x.length; k++) n.push(x[k - 1] - x[k]);
    return n;
  }

  // E[IS] = gamma * sum n_k x_k + (eta / tau) * sum n_k^2
  function expectedCost(p, x) {
    var n = trades(x), a = 0, b = 0;
    for (var k = 0; k < n.length; k++) { a += n[k] * x[k + 1]; b += n[k] * n[k]; }
    return p.gamma * a + p.eta / p.tau * b;
  }

  // Var[IS] = sigma^2 * tau * sum_{k=1..N} x_k^2
  function costVariance(p, x) {
    var s = 0;
    for (var k = 1; k < x.length; k++) s += x[k] * x[k];
    return p.sigma * p.sigma * p.tau * s;
  }

  function objective(p, x) { return expectedCost(p, x) + p.lam * costVariance(p, x); }

  // Sell evenly over the first m turns, then hold nothing (m = N is TWAP).
  function evenHoldings(p, m) {
    var x = [];
    for (var j = 0; j <= p.N; j++) x.push(j >= m ? 0 : p.X * (1 - j / m));
    return x;
  }

  var AC = {
    DEFAULTS: DEFAULTS, params: params, etaTilde: etaTilde, T: T, kappa: kappa,
    twapHoldings: twapHoldings, optimalHoldings: optimalHoldings, evenHoldings: evenHoldings,
    trades: trades, expectedCost: expectedCost, costVariance: costVariance, objective: objective
  };
  if (typeof module !== "undefined" && module.exports) module.exports = AC;
  else root.AC = AC;
})(this);
