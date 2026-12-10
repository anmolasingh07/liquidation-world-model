"""The explainer site's JS Almgren-Chriss code (site/js/ac.js) must match market.py and ac.py."""

import dataclasses
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

import ac
from market import MarketParams

AC_JS = Path(__file__).resolve().parent.parent / "site" / "js" / "ac.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")

CASES = [
    {},
    {"lam": 1e-8},
    {"lam": 1e-7},
    {"lam": 1e-5},
    {"lam": 3e-5},
    {"lam": 1e-12},
    {"lam": 1e-4, "N": 50},
    {"N": 5, "tau": 2.0, "sigma": 1.2},
    {"X": 250_000.0, "gamma": 1e-6, "eta": 5e-5, "lam": 2e-6},
]

SCRIPT = """
const AC = require(process.argv[1]);
const cases = JSON.parse(require("fs").readFileSync(0, "utf8"));
const out = cases.map((c) => {
  const p = AC.params(c);
  const opt = AC.optimalHoldings(p), twap = AC.twapHoldings(p);
  const moments = (x) => [AC.expectedCost(p, x), AC.costVariance(p, x), AC.objective(p, x)];
  return {kappa: AC.kappa(p), optimal: opt, twap: twap, trades: AC.trades(opt),
          optimal_moments: moments(opt), twap_moments: moments(twap)};
});
process.stdout.write(JSON.stringify({defaults: AC.DEFAULTS, cases: out}));
"""


@pytest.fixture(scope="module")
def js():
    res = subprocess.run(
        [NODE, "-e", SCRIPT, str(AC_JS)], input=json.dumps(CASES), capture_output=True, text=True, check=True
    )
    return json.loads(res.stdout)


def test_defaults_match_market_params(js):
    assert js["defaults"] == pytest.approx(dataclasses.asdict(MarketParams()), rel=0, abs=0)
    assert set(js["defaults"]) == {f.name for f in dataclasses.fields(MarketParams)}


@pytest.mark.parametrize("i", range(len(CASES)))
def test_js_matches_python(js, i):
    p = MarketParams(**CASES[i])
    out = js["cases"][i]
    opt, twap = ac.optimal_holdings(p), ac.twap_holdings(p)
    assert out["kappa"] == pytest.approx(ac.kappa(p), rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(out["optimal"], opt, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(out["twap"], twap, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(out["trades"], ac.trades(opt), rtol=1e-12, atol=1e-6)
    for key, x in (("optimal_moments", opt), ("twap_moments", twap)):
        py = [ac.expected_cost(p, x), ac.cost_variance(p, x), ac.objective(p, x)]
        np.testing.assert_allclose(out[key], py, rtol=1e-11)


def test_default_first_trade_is_front_loaded(js):
    first = js["cases"][0]["trades"][0] / MarketParams().X
    assert first == pytest.approx(0.111, abs=1e-3)
