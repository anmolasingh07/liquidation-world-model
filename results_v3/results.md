# v3 results

## Headline

- **Dream vs `plugin_linear_sqrt`:** Yes — the dream trader beats `plugin_linear_sqrt` at two standard errors (lower objective across seeds).
- **Dream vs `plugin_power`:** The dream trader beats `plugin_power` at two standard errors (lower objective across seeds).
- **World-model gap to `C_real`:** The dream trader's `world_model` gap to `C_real` is indistinguishable from zero at two standard errors.

## Setup

Sqrt market (`impact="sqrt"`, `intraday=2`, `fill_noise=0.02`, `c=0.001414`), buffer `data/buffer_sqrt.parquet` (500,000 rows, 256,334 episodes, 25,343 `done` rows). For seeds 0-4: `Ensemble(K=5)` fit on all buffer rows, epistemic `T=1.0` (`beta=0`) dream controller and `C_real` trained with `train.train` (300 generations, popsize 64, 16 rollouts, sigma0 0.5, decay 0.98). All policies scored on the same 20,000 CRN sqrt-market paths (seed 1).

## 1. Scoring on 20,000 CRN paths

Capture = `(TWAP - x) / (TWAP - optimum)` on the CRN paths.

| policy | CRN objective (mean ± SE) | capture | analytic objective | gap to optimum |
|---|---|---|---|---|
| true optimum (`ac_sqrt`) | 27,641 | 100.0% | 27,144 | 0.0 |
| TWAP | 39,479 | 0.0% | 37,836 | 11,838.0 |
| `plugin_linear_sqrt` | 29,416 | 85.0% | 28,814 | 1,775.0 |
| `plugin_power` | 28,267 | 94.7% | 27,696 | 625.5 |
| `C_real` | 27,873 ± 128 | 98.0% ± 1.1% | 27,588 ± 139 | 231 ± 128 |
| `dream` (epistemic T=1.0) | 27,803 ± 65 | 98.6% ± 0.5% | 27,528 ± 77 | 162 ± 65 |

| seed | `C_real` | `dream` | `world_model` gap | `dream` capture | `C_real` capture | dream obj in dream |
|---|---|---|---|---|---|---|
| 0 | 28,344 | 28,019 | -325 | 96.8% | 94.1% | 27,201 |
| 1 | 27,901 | 27,709 | -192 | 99.4% | 97.8% | 27,101 |
| 2 | 27,612 | 27,788 | 176 | 98.8% | 100.2% | 27,615 |
| 3 | 27,812 | 27,858 | 46 | 98.2% | 98.6% | 26,718 |
| 4 | 27,693 | 27,642 | -51 | 100.0% | 99.6% | 27,108 |

## 2. Paired-by-seed 2-SE tests (n = 5)

Negative `diff` means the first policy achieves a lower (better) objective than the second.

| test | diff | SE | per seed | significant at 2 SE |
|---|---|---|---|---|
| dream - plugin_linear_sqrt | -1,613 | 65 | -1,398, -1,708, -1,629, -1,558, -1,774 | yes |
| dream - plugin_power | -464 | 65 | -248, -558, -479, -409, -625 | yes |
| dream - C_real (world_model gap) | -69 | 88 | -325, -192, 176, 46, -51 | no |
| C_real - plugin_linear_sqrt | -1,544 | 128 | -1,072, -1,516, -1,805, -1,604, -1,723 | yes |
| C_real - plugin_power | -394 | 128 | 77, -366, -655, -455, -573 | yes |

## 3. Schedules

![schedules](schedules.png)

## 4. Learned vs true impact curves (n/X in 0-45%)

Evaluated at `t_left_frac` in {1.0, 0.5, 0.05} (`x_left_frac` = 1.0, 0.5, and `n/X` respectively; `last_return = 0`). Each entry is the mean ± SE across seeds 0-4 of the ensemble-mean error.

| t_left_frac | step | V_k | temp RMSE ($/sh) | temp max abs ($/sh) | perm RMSE ($/sh) | perm max abs ($/sh) |
|---|---|---|---|---|---|---|
| 1 | 1 | 1.727 | 0.0019 ± 0.0000 | 0.0104 ± 0.0004 | 0.0060 ± 0.0006 | 0.0112 ± 0.0013 |
| 0.5 | 11 | 0.579 | 0.0038 ± 0.0000 | 0.0250 ± 0.0003 | 0.0023 ± 0.0003 | 0.0046 ± 0.0005 |
| 0.05 | 20 | 1.727 | 0.0019 ± 0.0000 | 0.0125 ± 0.0002 | 0.0042 ± 0.0003 | 0.0084 ± 0.0005 |

![impact curves](impact_curves.png)

## 5. Zero-trade dS diagnostic

Predicted E[dS] at `n_shares = 0` (truth 0) over the 20x20 `(t_left_frac, x_left_frac)` grid (`last_return = 0`). True per-step dS std is `sigma = 0.5`.

| model | max abs over grid | at (t_left, x_left) | mean abs | max abs over single members |
|---|---|---|---|---|
| v3_s0 | 1.17e-02 | (0.05, 0.975) | 4.05e-03 | 1.96e-02 |
| v3_s1 | 1.16e-02 | (1.00, 0.975) | 5.03e-03 | 2.71e-02 |
| v3_s2 | 1.36e-02 | (1.00, 0.975) | 3.58e-03 | 3.54e-02 |
| v3_s3 | 1.06e-02 | (0.05, 0.975) | 5.26e-03 | 3.27e-02 |
| v3_s4 | 1.16e-02 | (0.20, 0.975) | 4.23e-03 | 2.32e-02 |

Worst max |predicted zero-trade dS| across seeds: `1.36e-02`.

![zero-trade dS](zero_trade_dS.png)

## 6. Plug-in parameter estimates

- `plugin_linear_sqrt` (500,000 rows): gamma = 2.533e-06 ± 3.1e-08, eta = 7.875e-06 ± 4.8e-09, sigma = 0.4994 ± 5.0e-04.
- `plugin_power` (500,000 non-zero rows): gamma = 2.533e-06 ± 3.1e-08, c = 0.00249 ± 1.0e-05, p = 0.4475 ± 0.0004, fill_noise = 0.0402 ± 4.0e-05, sigma = 0.4994 ± 5.0e-04.
