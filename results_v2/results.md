# v2 results

## Success criteria

- **(a)** The dream controller's world_model gap (real objective of the epistemic T=1.0, beta=0 dream controller minus that of C_real, paired by seed) is indistinguishable from 0 at 2 SE: |mean| <= 2 SE over seeds 0-4.
- **(b)** How the dream controller compares with plug-in AC (`evaluate.plugin_ac` on the same buffer), on the same 20,000 CRN TrueMarket paths, paired by seed.

## Verdict

- **(a) Not met.** world_model gap = 140 ± 38 (2 SE = 77; n = 5 seeds). v1 epistemic T=1.0 gap was 356 ± 204; paired difference v2 - v1 = -216 ± 224 (not significant at 2 SE).
- **(b)** Dream controller worse than plug-in AC by 202 ± 47 (significant at 2 SE). Dream 34,596 ± 47 vs plug-in AC 34,394 (AC optimum 34,394).
- C_real is worse than plug-in AC by 62 ± 36 (not significant at 2 SE).

With 5 seeds a 2-SE test only detects gaps of roughly 2-3x the seed SE, so 'indistinguishable' bounds the gap (here |gap| <~ 216) rather than proving it is 0.

## 1. World model: Ensemble(K=5) on all rows of data/buffer.parquet

Buffer: 500,000 rows, 256,334 episodes (25,343 `done` rows). gamma and eta are `run_experiment.impact_slopes` 0-10% of X slopes at the episode start; sigma is `run_experiment.learned_sigma` (mean predicted std of dS, aleatoric + epistemic) over the fitted rows. Bootstrap SE: 30 refits of the seed-0 Ensemble on episode-resampled buffers (as v1). v1 sigma had no bootstrap SE.

| | truth | v2 seed 0 ± boot SE (ratio) | v2 seeds 0-4 mean ± SE | v1 M_main (38k done=False rows) | v1 M_all (40k rows) |
|---|---|---|---|---|---|
| gamma | 2.500e-06 | 2.417e-06 ± 5.2e-07 (0.967) | 1.914e-06 ± 1.9e-07 | 1.986e-06 ± 2.2e-06 (0.79) | 2.144e-06 ± 2.0e-06 (0.86) |
| eta | 2.000e-05 | 1.997e-05 ± 4.7e-09 (0.999) | 1.997e-05 ± 1.9e-08 | 1.994e-05 ± 1.8e-08 (1.00) | 2.001e-05 ± 3.0e-08 (1.00) |
| sigma | 5.000e-01 | 4.994e-01 ± 8.0e-04 (0.999) | 4.997e-01 ± 1.4e-04 | 5.021e-01 (1.00) | 5.019e-01 (1.00) |

Plug-in AC (OLS on the same 500,000 rows): gamma 2.559e-06 ± 5.3e-08, eta 2.000e-05 ± 4.1e-22, sigma 0.4994 ± 5.0e-04.

`evaluate.plugin_ac` requires each episode's `step` to run 1..k, which mid-day episodes (first step N - steps_left + 1) violate, so it is given the buffer with `step` renumbered 1..k within each episode. Its regressions only use `step` for ordering and the contiguity check, and every episode starts at S0, so the estimates are those of the original rows.

## 2-4. Controllers on the 20,000 CRN TrueMarket paths (seed 1)

Dream controller: `DreamMarket(Ensemble_s, T=1.0, mode="epistemic")`, beta = 0. C_real: TrueMarket. Both trained by `train.train` with C_real's CMA-ES settings (300 generations, popsize 64, 16 rollouts, sigma0 0.5, decay 0.98) on the batched markets; seed s is both the world-model and the CMA-ES seed. Static schedules are scored with `evaluate.benchmarks` on the same paths.

| policy | real objective (mean ± SE over seeds) | world_model gap | gap to AC optimum |
|---|---|---|---|
| AC optimum | 34,394 | | 0.0 |
| TWAP | 38,954 | | 4,559.8 |
| plug-in AC (buffer) | 34,394 | | 0.3 |
| C_real | 34,456 ± 36 | | 62 ± 36 |
| dream (epistemic T=1.0) | 34,596 ± 47 | 140 ± 38 | 202 ± 47 |

| seed | C_real | dream | world_model gap | v1 gap | dream objective in the dream |
|---|---|---|---|---|---|
| 0 | 34,597 | 34,724 | 127 | 121 | 32,969 |
| 1 | 34,428 | 34,502 | 75 | 95 | 31,777 |
| 2 | 34,419 | 34,599 | 180 | 129 | 32,619 |
| 3 | 34,429 | 34,481 | 52 | 1,165 | 32,012 |
| 4 | 34,407 | 34,672 | 265 | 271 | 32,877 |

C_real reproduces v1's seed-study C_real exactly: True.

## 5. Paired 2-SE tests (paired by seed, n = 5)

| test | diff | SE | per seed | significant at 2 SE |
|---|---|---|---|---|
| v2 gap - v1 epistemic T=1.0 gap | -216 | 224 | 6, -20, 51, -1,113, -6 | no |
| dream - plug-in AC (real objective) | 202 | 47 | 330, 108, 205, 87, 278 | yes |
| dream - C_real (real objective) = v2 world_model gap | 140 | 38 | 127, 75, 180, 52, 265 | yes |
| C_real - plug-in AC (real objective) | 62 | 36 | 203, 34, 25, 35, 13 | no |

Plug-in AC does not depend on the seed, so its comparisons carry only the controllers' seed-to-seed spread.

## 6. Coverage

Cell = one `t_left_frac` value (one step) x one `x_left_frac` bin of width 0.05. Share = fraction of the pre-trade states visited on the 20,000 CRN paths that lie in a buffer cell with >= 500 rows. The controllers ignore `last_return` and holdings do not depend on prices, so every path visits the same 20 states.

| policy | share | fewest buffer rows in a visited cell | steps in thin cells |
|---|---|---|---|
| dream_s0 | 100% | 619 | - |
| dream_s1 | 100% | 619 | - |
| dream_s2 | 100% | 619 | - |
| dream_s3 | 100% | 619 | - |
| dream_s4 | 100% | 619 | - |
| c_real_s0 | 100% | 619 | - |
| c_real_s1 | 100% | 619 | - |
| c_real_s2 | 100% | 619 | - |
| c_real_s3 | 100% | 619 | - |
| c_real_s4 | 100% | 619 | - |
| plugin_ac | 100% | 619 | - |
| ac | 100% | 619 | - |

## 7. Holdings

![holdings](holdings.png)

![C_real holdings](holdings_c_real.png)
