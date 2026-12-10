# CONTRACT.md

Source of truth for all interfaces in this repo. Changing anything here must be
called out in the PR title. Python 3.12. Seeds are explicit everywhere; there is
no hidden global RNG state. Runs on CPU or torch `"mps"`; no CUDA assumptions.

Status: **implemented** = `market.py`, `ac.py`, `ac_sqrt.py`, `collect.py`, `world_model.py` (`WorldModel`, `Ensemble`, `DreamMarket`), `evaluate.py`, `controller.py`. Everything else is **specified
only** and must follow this contract when it is built.

## Conventions

- Selling program: liquidate `X` shares over `N` periods of length `tau`, `T = N * tau`, `t_k = k * tau`.
- `n_k` = shares sold in period `k` (`k = 1..N`), `v_k = n_k / tau`.
- `x_k` = shares still held after period `k`; `x_0 = X`, `x_N = 0`, so `n_k = x_{k-1} - x_k`.
- A *static schedule* is a non-increasing holdings array `x` of length `N + 1` with `x[0] = X`, `x[N] = 0`.
- Cost = implementation shortfall `IS = X * S0 - sum_k n_k * fill_k`.
- Objective = `mean(IS) + lam * var(IS)`.

## `market.py` (implemented)

### `MarketParams` (frozen dataclass)

| field   | default  | meaning |
|---------|----------|---------|
| `X`     | 100000   | shares to sell |
| `N`     | 20       | number of periods |
| `tau`   | 1.0      | period length |
| `S0`    | 100.0    | initial mid price |
| `sigma` | 0.5      | volatility, $/share per sqrt(unit time) |
| `gamma` | 2.5e-6   | permanent impact, $/share per (share/unit time) |
| `eta`   | 2e-5     | temporary impact, $/share per (share/unit time) |
| `lam`   | 1e-6     | risk aversion |

Properties: `T = N * tau`, `eta_tilde = eta - gamma * tau / 2`.
Construction asserts `eta_tilde > 0`. With the defaults `kappa * T ≈ 2.31`, so the
optimal schedule is front loaded (first trade ≈ 11.1% of `X` vs 5% for TWAP).

### `TrueMarket(params: MarketParams | None = None, seed: int = 0, impact: str = "linear", fill_noise: float = 0.0, c: float = SQRT_C, intraday: float = 0.0)`

Ground truth. Discrete Almgren-Chriss dynamics with `xi_k ~ N(0, 1)` iid drawn
from `numpy.random.default_rng(seed)`:

```
fill_k = S_{k-1} - eta * v_k
S_k    = S_{k-1} + sigma * sqrt(tau) * xi_k - tau * gamma * v_k
```

- `reset(x_frac: float = 1.0, steps_left: int | None = None, last_return: float = 0.0) -> obs`: starts a new
  episode with `k = N - steps_left`, `S = S0`, `x = x_frac * X` and the given `last_return` (`steps_left = None`
  means `N`).
  The defaults give the full-day episode (`k = 0`, `x = X`) exactly. Raises `ValueError` unless
  `0 <= x_frac <= 1` and `steps_left` is an integer in `[1, N]`. `reset` draws no randomness. The RNG is
  **not** reseeded, so consecutive episodes are independent and the whole
  sequence is reproducible from `seed`. The episode runs `steps_left` steps.
- `step(n_shares: float) -> (obs, fill_price, done, info)`:
  - `n_shares` is clipped to `[0, x_left]`.
  - On the final step (`k == N`) all remaining shares are sold regardless of `n_shares`.
  - `fill_price: float` = `fill_k` above. `done: bool` is `True` after step `N`.
  - `info: dict` has `n_shares` (executed, after clipping/forcing), `dS = S_k - S_{k-1}`,
    `S = S_k`, `step = k`; when `done`, also `cost` = implementation shortfall of the episode,
    `x_start * S0 - sum n_k * fill_k` with `x_start = x_frac * X` (`X * S0 - ...` for a default `reset`).
  - Calling `step` after `done` raises `RuntimeError`.
- `obs`: `np.ndarray`, shape `(3,)`, `float64`:
  `[t_left_frac, x_left_frac, last_return]` where
  `t_left_frac = (N - k) / N`, `x_left_frac = x_k / X`,
  `last_return = dS_k / S_{k-1}` (0.0 right after `reset`).

#### Square-root impact and fill noise

Module constants: `SQRT_C = 0.10 / sqrt(5000)` (so `c * sqrt(5000) = eta * 5000 = $0.10`/share at TWAP pace) and
`SQRT_FILL_NOISE = 0.02` ($/share). With `impact="sqrt"` the temporary impact per share is `c * sqrt(n_k)`
(shares, not rate); the permanent impact stays linear:

```
fill_k = S_{k-1} - c * sqrt(n_k) + fill_noise * eps_k
S_k    = S_{k-1} + sigma * sqrt(tau) * xi_k - tau * gamma * v_k
```

- `fill_noise = sigma_f > 0` adds `sigma_f * eps_k` to every fill (either `impact`), one `eps_k ~ N(0, 1)` per step
  from `market.fill_noise_rng(seed) = default_rng(SeedSequence(seed, spawn_key=(1,)))`, a stream independent of the
  price shocks: the same seed gives the same `xi_k` with or without fill noise. `fill_noise = 0` draws nothing.
- `impact` must be `"linear"` or `"sqrt"`, `c > 0`, `fill_noise >= 0`, else `ValueError`. `eta` is unused under `"sqrt"`.
- The defaults (`impact="linear"`, `fill_noise=0.0`) are the market above, bit for bit.
- `sqrt_market(params=None, seed=0, intraday=0.0)` = `TrueMarket(params, seed, impact="sqrt",
  fill_noise=SQRT_FILL_NOISE, c=SQRT_C, intraday=intraday)`, **the sqrt market**.

#### Intraday volume profile

`volume_profile(N, intraday=0.0) -> np.ndarray` (shape `(N,)`): `V_k` proportional to `1 + a * ((k - (N+1)/2) / ((N-1)/2))^2`
for `k = 1..N` (for `N = 20`: `(k - 10.5) / 9.5`), normalised to mean 1; `a = intraday`, `a > 0` is a U shape
(for `a = 2`: `V_1 = V_20 = 1.727`, `V_10 = V_11 = 0.579`). With `intraday = a != 0` the temporary impact depends on
participation `n_k / V_k`, at the absolute step `k` (mid-day starts included):

```
sqrt:   fill_k = S_{k-1} - c * sqrt(n_k) / sqrt(V_k) + fill_noise * eps_k
linear: fill_k = S_{k-1} - eta * v_k / V_k            + fill_noise * eps_k
```

The permanent impact and the price process are unchanged. Finite `intraday > -1` (positive volume), else `ValueError` (also from `volume_profile`, so from the `ac_sqrt` functions).
`intraday = 0` (default) is the market above, bit for bit.

Any object with this `reset` / `step` / `obs` interface is a **Market**. Only `TrueMarket.reset` takes the
mid-day start arguments; `DreamMarket.reset()` and the batched markets' `reset()` always start a full-day episode.

### Batched markets

`TrueMarket` stores `seed`. `TrueMarket.batch(n_copies: int, n_rollouts: int) -> BatchTrueMarket` and
`DreamMarket.batch(...) -> BatchDreamMarket` emulate `n_copies` fresh copies of the market *as constructed*,
each running `n_rollouts` consecutive episodes, advanced together (`B = n_copies * n_rollouts`). Row `b` is
episode `b % n_rollouts` of copy `b // n_rollouts` and gets exactly the random draws of that episode of the
unbatched market, so copies share common random numbers.

`BatchTrueMarket(params=None, seed=0, n_rollouts=1, n_copies=1, impact="linear", fill_noise=0.0, c=SQRT_C, intraday=0.0)` (and `BatchDreamMarket`, below): `reset() -> obs`
of shape `(B, 3)`; `step(n_shares: np.ndarray (B,)) -> (obs (B, 3), fill_price (B,), done: bool, info)` with the
`TrueMarket` semantics per row and `info` values as arrays of shape `(B,)` (`cost` when done). `BatchTrueMarket`
costs equal `TrueMarket` costs exactly; `BatchDreamMarket` costs match `DreamMarket` to float32 summation order
(tested at `rtol=1e-5`).

`TrueMarket.batch` passes its `impact`, `fill_noise`, `c` and `intraday` on; batched fill noise uses the same `eps` draws as the
unbatched episodes.

## `ac.py` (implemented)

All functions take a `MarketParams`. Holdings arrays are `np.ndarray` of shape `(N + 1,)`.
The moment functions raise `ValueError` for anything that is not a static schedule (see Conventions).

- `eta_tilde(params) -> float`: `eta - gamma * tau / 2`.
- `kappa(params) -> float`: the root of `(2 / tau^2) * (cosh(kappa * tau) - 1) = lam * sigma^2 / eta_tilde`,
  i.e. `kappa = arccosh(1 + lam * sigma^2 * tau^2 / (2 * eta_tilde)) / tau`.
- `optimal_holdings(params) -> np.ndarray`: `x_j = X * sinh(kappa * (T - t_j)) / sinh(kappa * T)`
  (TWAP when `kappa * T -> 0`).
- `twap_holdings(params) -> np.ndarray`: `x_j = X * (1 - j / N)`.
- `trades(holdings) -> np.ndarray`: shape `(N,)`, `n_k = x_{k-1} - x_k`.
- `expected_cost(params, holdings) -> float`: exact for `TrueMarket`,
  `E[IS] = gamma * sum_k n_k * x_k + (eta / tau) * sum_k n_k^2`
  `= gamma * X^2 / 2 + (eta_tilde / tau) * sum_k n_k^2`.
- `cost_variance(params, holdings) -> float`: `Var[IS] = sigma^2 * tau * sum_{k=1..N} x_k^2`.
- `objective(params, holdings) -> float`: `expected_cost + lam * cost_variance`.

## `ac_sqrt.py` (implemented)

Static schedules in the sqrt market, generalised to temporary impact `c * n^power` (`power = 0.5` is the sqrt
market; `power = 1`, `c = eta / tau`, `fill_noise = 0` is the linear market). Same holdings checks as `ac.py`.
Defaults `c=SQRT_C`, `fill_noise=SQRT_FILL_NOISE`, `power=0.5`, `intraday=0.0`, i.e. `sqrt_market`. `lam` comes from
`params`. `intraday = a` uses temporary impact `c * (n_k / V_k)^power` with `V = volume_profile(N, a)` (for `power = 0.5`,
`sqrt_market(intraday=a)`); `intraday = 0` is the flat profile, bit for bit.

- `expected_cost(params, holdings, c=SQRT_C, power=0.5, intraday=0.0) -> float`: exact,
  `E[IS] = gamma * sum_k n_k x_k + c * sum_k V_k^-power * n_k^(1 + power)`.
- `cost_variance(params, holdings, fill_noise=SQRT_FILL_NOISE) -> float`: exact,
  `Var[IS] = sigma^2 * tau * sum_{k=1..N} x_k^2 + fill_noise^2 * sum_k n_k^2` (independent of `intraday`).
- `objective(params, holdings, c=SQRT_C, fill_noise=SQRT_FILL_NOISE, power=0.5, intraday=0.0) -> float`: `E + lam * Var`.
- `optimise(params, c=SQRT_C, fill_noise=SQRT_FILL_NOISE, power=0.5, x0=None, intraday=0.0) -> dict`: minimises `objective` over
  static schedules with scipy SLSQP and an analytic gradient, on `u = n / X` with `0 <= u_k <= 1`, `sum u_k = 1`.
  The objective is nonconvex for `power < 1`, so it multi-starts from `x0` (default `ac.optimal_holdings(params)`),
  TWAP, geometric `u_k ~ r^k` (`r = 0.8, 0.5`) the immediate sale and the cheapest single-period sale, and returns the best successful run. Deterministic. Returns
  `{"holdings", "objective", "success", "nit", "message"}`.
- `optimal_holdings(params, c=SQRT_C, fill_noise=SQRT_FILL_NOISE, power=0.5, intraday=0.0) -> np.ndarray`: `optimise(...)["holdings"]`;
  `RuntimeError` if SLSQP fails.

## Buffer parquet schema (specified only)

One row per market step (transition). Written/read with pandas + pyarrow.

| column        | dtype   | meaning |
|---------------|---------|---------|
| `episode_id`  | int64   | unique per episode within a buffer |
| `step`        | int32   | `k`, 1..N (the step that produced this row); a mid-day episode starts at `N - steps_left + 1` |
| `t_left_frac` | float64 | obs **before** the step |
| `x_left_frac` | float64 | obs **before** the step |
| `last_return` | float64 | obs **before** the step |
| `n_shares`    | float64 | shares executed (`info["n_shares"]`, after clipping/forcing) |
| `dS`          | float64 | `info["dS"]` |
| `fill_price`  | float64 | fill price returned by `step` |
| `done`        | bool    | `done` returned by `step` |
| `source`      | string  | who generated the row, e.g. `"true"`, `"dream"`, `"twap"`, `"ac"`, `"random"`, `"controller"` |

The obs after the step is the next row's obs within the same episode; for a `done` row it is
`[0, 0, dS / S_{N-1}]`. An episode may stop without a `done` row (e.g. `collect.main` records at most
`max_steps` steps); its last row's next obs is `[t_left_frac - 1/N, x_left_frac - n_shares / X, dS / S_{k-1}]`.

### `collect.py`

- `RandomPolicy(params=None, seed=0, max_frac=0.10, sizing="pace")`: `act(obs)` sells
  `min(U(0, 2 * x_left / steps_left), max_frac * X)` (`sizing="pace"`) or `U(0, min(x_left, max_frac * X))`
  (`sizing="uniform"`, independent of steps left); other `sizing` raises `ValueError`.
- `rollout(policy, market, n, source, start_id=0, starts=None, max_steps=None) -> DataFrame`: `n` episodes in the
  buffer schema; `starts`, if given, is a length-`n` sequence of `market.reset` argument tuples. `max_steps`, if
  given, stops recording each episode after that many steps.
- `append_episodes(policy, n, source, path="data/buffer.parquet", params=None, seed=None) -> DataFrame`: appends
  `n` full-day `TrueMarket` episodes; ids continue from the buffer's max; `seed=None` uses the first new id.
- `random_starts(n_rows, params, seed, max_steps=None) -> list[(x_frac, steps_left, last_return)]`:
  `x_frac ~ U(0, 1]`, `steps_left ~ U{1..N}`; mid-day starts (`steps_left < N`) get
  `last_return = sigma * sqrt(tau) * z / S0`, `z ~ N(0, 1)` (the true one-step return from `S0` without impact),
  full-day starts get 0. Recorded lengths `min(steps_left, max_steps)` sum to exactly `n_rows` (the last episode is
  shortened to fit).
- `main(n_rows=500_000, path="data/buffer.parquet", seed=0, max_steps=2, impact="linear", fill_noise=0.0, intraday=0.0, max_frac=0.10, sizing="pace")` (`python collect.py`): writes
  `data/buffer.parquet` with exactly `n_rows` `source="random"` rows of `RandomPolicy` on `TrueMarket`, each episode
  started from `random_starts` and recorded for at most `max_steps` steps. The forced final sale only appears
  when an episode reaches step `N` within them. Policy, market and start seeds come from `SeedSequence(seed).generate_state(3)`.
  `impact` / `fill_noise` / `intraday` select the `TrueMarket`; `max_frac` / `sizing` set the `RandomPolicy`.
- `main_sqrt(n_rows=500_000, path="data/buffer_sqrt.parquet", seed=0, max_steps=2, intraday=SQRT_BUFFER_INTRADAY,
  max_frac=SQRT_BUFFER_MAX_FRAC, sizing=SQRT_BUFFER_SIZING)` (`python collect.py --sqrt`): `main` in the sqrt market
  (`impact="sqrt"`, `fill_noise=SQRT_FILL_NOISE`) with `SQRT_BUFFER_INTRADAY = 2.0`, `SQRT_BUFFER_MAX_FRAC = 0.35` and
  `SQRT_BUFFER_SIZING = "uniform"`, so trades are `U(0, min(x_left, 0.35 * X))` at every time of day. Same starts and
  price shocks as `main(seed=seed)`; trades equal `main(seed=seed, max_frac=0.35, sizing="uniform")`'s.
- `coverage(df, params=None, bins=20, max_frac=0.10, trade_bins=20, big_frac=0.25) -> dict`: `rows`, `episodes`, `done_rows`, `cells` (an `(N, bins)`
  int array of pre-trade rows, row `steps_left - 1 = rint(t_left_frac * N) - 1`, column `floor(x_left_frac * bins)`
  clipped to `bins - 1`), `cell_min`, `cell_median`, `cell_max`, `cells_under_500` and `cap_share` (share of non-done
  rows executed at `max_frac * X`), `trade_cells` (an `(N, trade_bins)` int array over all rows, same row index,
  column `floor(n_shares / X * trade_bins)` clipped to `trade_bins - 1`) and `big_trade_rows` (`(N,)`, rows with
  `n_shares / X > big_frac` per steps left; `[N - 1]` is `t_left_frac = 1.0`).

## `world_model.py` (implemented)

### `WorldModel(params: MarketParams | None = None, seed: int = 0, hidden=64, n_layers=2, epochs=10, batch_size=1024, lr=3e-3, device="cpu")`

Learns `p(dS, fill_price | obs, n_shares)` from buffer data. MLP on
`(t_left_frac, x_left_frac, last_return, n_shares / X)` outputting the mean and log variance of a
diagonal Gaussian over `(dS, fill_price - S_{k-1})`, trained on Gaussian NLL. The fill head is
relative to the pre-trade mid `S_{k-1}` because `obs` carries no price level; `fit` rebuilds
`S_{k-1}` per episode as `params.S0 + sum of earlier dS`, so every episode in the buffer must contain
contiguous steps starting from `S = S0` (true for full-day episodes and for mid-day `TrueMarket.reset(x_frac, steps_left)`
starts, whose first step is `N - steps_left + 1`).

- `fit(df: pandas.DataFrame) -> WorldModel`: train on rows matching the buffer schema; returns `self`.
- `sample(obs: np.ndarray, n_shares: float, temperature: float, S_prev: float) -> (dS: float, fill_price: float)`:
  draw one transition. The variance is multiplied by `temperature`: `1.0` samples the learned distribution,
  `0.0` returns its mean, `> 1` widens it. `S_prev` (required) is the pre-trade mid `S_{k-1}` used to place
  `fill_price`; `None` raises `ValueError`. Randomness comes from `self.rng = numpy.random.default_rng(seed)`.
- `predict(obs, n_shares, S_prev) -> (mean, var)`: batched moments, each shape `(B, 2)`, columns `(dS, fill_price)`;
  `S_prev` is required (scalar or shape `(B,)`), `None` raises `ValueError`.
- `save(path: str | os.PathLike) -> None`
- `load(path: str | os.PathLike) -> WorldModel` (classmethod): round-trips `save` exactly (weights, normalization, RNG state).

### `Ensemble(K: int = 5, params: MarketParams | None = None, seed: int = 0, **world_model_kwargs)`

`K` independently seeded `WorldModel`s, each fit on a bootstrap resample of episodes. Same
`fit` / `sample` / `predict` / `save` / `load` interface as `WorldModel` (usable wherever one is).
`sample` picks one member uniformly per call (temperature `0.0` returns the average member mean).

- `disagreement(obs, n_shares) -> np.ndarray`: std across member means for `(dS, fill_price)` (independent of `S_prev`);
  shape `(2,)` for a single obs, `(B, 2)` for a batch.
- `predict_members(obs, n_shares, S_prev) -> (means, vars)`: each shape `(K, B, 2)`.

### `DreamMarket(world_model: WorldModel | Ensemble, temperature: float, params: MarketParams | None = None, seed: int = 0, mode: str = "variance")`

Same interface and semantics as `TrueMarket` (`reset`, `step`, `obs`, clipping,
forced final sale, `info` keys, `cost` on `done`), except `dS` and
`fill_price` come from `world_model.sample(obs, n_shares, temperature, S_prev=S)` with `S` its own tracked mid. The
dream market tracks its own `S`, `x`, `k` and computes `obs` exactly as `TrueMarket` does.
`params` defaults to `world_model.params`. Construction reseeds `world_model.rng` with `seed`, so a
factory building DreamMarkets with a fixed seed reproduces the same paths.

`mode="variance"` (default, the behaviour above): each step calls `world_model.sample(..., temperature)`.
`mode="epistemic"` (Ensemble only, else `ValueError`): at each episode's first step draw one member `i` from
`world_model.rng`; every step returns `mean + temperature * (mean_i - mean) + sqrt(var_i) * z`, `z ~ N(0, I_2)` from
`world_model.rng` (`mean` = average member mean), via `Ensemble.sample_epistemic(obs, n_shares, temperature, S_prev,
member)`. Temperature scales only the member's deviation from the ensemble mean, never the learned noise.

### Batched world-model path

- `WorldModel.batch_noise(n_draws, temperature) -> np.ndarray (n_draws, 2)` / `Ensemble.batch_noise(...) -> (idx, z) | None`:
  the draws `n_draws` consecutive `sample` calls would take from `self.rng` (Ensemble at temperature 0 draws nothing).
- `sample_batch(obs (B, 3), n_shares (B,), temperature, S_prev (B,), noise) -> (dS (B,), fill_price (B,))`: batched
  `sample` using pre-drawn noise rows. `Ensemble.sample_batch` uses one stacked forward pass of all `K` members.
- `Ensemble.predict_members_stacked(obs, n_shares, S_prev) -> (means, vars)`, each `(K, B, 2)`: `predict_members` in
  one stacked forward pass under `torch.inference_mode()`. `Ensemble.disagreement_batch(obs, n_shares) -> (B, 2)`.
- `Ensemble.epistemic_noise(n_episodes, N) -> (member (n_episodes,), z (n_episodes, N, 2))` and
  `Ensemble.sample_batch_epistemic(obs, n_shares, temperature, S_prev, member (B,), z (B, 2))`: batched epistemic mode.
- `BatchDreamMarket(world_model, temperature, params=None, seed=0, n_rollouts=1, n_copies=1, mode="variance")`: see *Batched markets*.
  Construction reseeds `world_model.rng` with `seed` and consumes the draws of `n_rollouts` episodes, leaving it in
  the state the unbatched episodes would.

## `controller.py` (implemented)

### `Controller`

- `Controller.from_params(theta: np.ndarray, X: float = MarketParams.X) -> Controller` (classmethod): build from a flat
  float64 parameter vector (the CMA-ES search space). `Controller.n_params` gives its length.
  `X` is the episode's total shares (the market's `params.X`); `act` needs it to turn
  `x_left_frac` into shares. Raises `ValueError` if `theta` has the wrong shape.
- `act(obs: np.ndarray) -> float`: shares to sell this step (market clips to `[0, x_left]`).
- v1 uses only `obs[0]` (`t_left_frac`) and `obs[1]` (`x_left_frac`); `last_return` is ignored.

### `ControllerBatch(thetas: np.ndarray (C, n_params), n_rollouts: int = 1, X: float = MarketParams.X)`

`C` controllers on one batch: `act(obs (C * n_rollouts, 3)) -> (C * n_rollouts,)`, row `b` acting as
`Controller.from_params(thetas[b // n_rollouts]).act(obs[b])`.

## `evaluate.py` (implemented)

### `evaluate`

`evaluate(policy, market_factory, n_paths: int) -> dict`

- `policy`: any object with `act(obs) -> float` (e.g. a `Controller`, or a static-schedule wrapper).
- `market_factory`: zero-argument callable returning a fresh, seeded Market
  (`TrueMarket` or `DreamMarket`). `evaluate` calls it once and runs `n_paths`
  episodes on it via `reset()`, so results are reproducible from the factory's seed.
- Returns `{"mean": float, "var": float, "objective": float}` over the `n_paths`
  episode costs, with `var` the sample variance (`ddof=1`) and
  `objective = mean + lam * var`, where `lam` is the market's `params.lam`.

### Common random numbers

`TrueMarket` draws exactly one `xi_k` per step and every episode started by a default `reset()` has `N` steps, so
markets built by the same seeded factory give episode `i` the same shocks for every
policy. Every helper below that takes a `market_factory` calls it once per policy, so
comparisons between policies use common random numbers.

### Helpers

- `StaticSchedule(params: MarketParams, holdings: np.ndarray)`: a policy that follows a static
  schedule. Raises `ValueError` like the `ac` moment functions. `act(obs)` sells
  `max(x_left - holdings[k + 1], 0)`, where `k = N - round(obs[0] * N)` and `x_left = obs[1] * X`.
- `rollout(policy, market) -> (holdings: np.ndarray, cost: float)`: one episode via `market.reset()`.
  `holdings` has shape `(N + 1,)` and holds the realised `x_0..x_N` (after clipping and the forced final sale).
- `episode_costs(policy, market_factory, n_paths: int) -> np.ndarray`: shape `(n_paths,)`, the
  per-episode costs that `evaluate` summarises. It calls the factory once and raises `ValueError` if `n_paths < 1`.
  `evaluate` raises `ValueError` if `n_paths < 2`.
- `compare(policies: Mapping[str, Policy], market_factory, n_paths: int) -> dict[str, dict]`:
  `{name: evaluate(policy, market_factory, n_paths)}`.
- `plugin_ac(buffer: pandas.DataFrame, params: MarketParams | None = None) -> dict`: plug-in Almgren-Chriss.
  It estimates `gamma`, `sigma` and `eta` from buffer rows (columns `episode_id`, `step`, `n_shares`, `dS`, `fill_price`)
  by OLS through the origin. `S_{k-1}` is rebuilt per episode as `params.S0` plus the earlier `dS`, so every
  episode must contain contiguous steps starting from `S = S0`: a full-day episode from step 1 or a mid-day
  `TrueMarket.reset` start from step `N - steps_left + 1` (the plug-ins below use the same rule).
  - `dS = -gamma * n + sigma * sqrt(tau) * xi`: `gamma` is minus the slope, `sigma` = residual sd (ddof = 1) / `sqrt(tau)`.
  - `S_{k-1} - fill_price = eta * (n / tau) + e`: `eta` is the slope.
  - `se` holds the OLS slope SEs, and `se(sigma) = sigma / sqrt(2 * (m - 1))` for `m` rows. In `TrueMarket` the
    fill is noiseless, so `se(eta)` is at float-rounding level.
  - `X`, `N`, `tau`, `S0` and `lam` come from `params`. Returns `{"holdings": ac.optimal_holdings(plug-in params),
    "params": plug-in MarketParams, "estimates": {"gamma", "sigma", "eta"}, "se": {"gamma", "sigma", "eta"}, "n_rows": int}`.
  - Raises `ValueError` for missing columns, fewer than 3 rows, non-contiguous episodes, or estimates with `eta_tilde <= 0`.
- `plugin_linear_sqrt(buffer, params=None) -> dict`: the linear plug-in for sqrt-market data: fits a linear `eta` to
  the fills and solves `ac.py`. Same estimator, output and errors as `plugin_ac`.
- `plugin_power(buffer, params=None) -> dict`: plug-in power-law impact.
  - `gamma`, `sigma` and their SEs as in `plugin_ac`.
  - `S_{k-1} - fill_price = c * n^p + fill_noise * eps` by nonlinear least squares (scipy `curve_fit`, Levenberg-Marquardt)
    on the rows with `n > 0`, solved as `a * (n / n0)^p` with `n0` the median trade and `c = a * n0^-p`, started from the
    log-log OLS fit. `se(p)` and `se(c)` from the `curve_fit` covariance (delta method for `c`); `cov_cp` is the
    `(c, p)` covariance. `fill_noise` = residual sd (ddof = 2) of the fit rows, `se = fill_noise / sqrt(2 * (m - 2))`.
  - Plugs into `ac_sqrt.optimise(plug-in params, c, fill_noise, power=p)`. Returns `{"holdings", "params" (MarketParams
    with the plug-in `gamma`, `sigma`), "estimates": {"gamma", "sigma", "c", "p", "fill_noise"}, "se": (same keys),
    "cov_cp", "n_rows", "n_fit"}`.
  - Raises `ValueError` like `plugin_ac`, for fewer than 3 rows with `n > 0`, for constant `n` (relative spread
    `<= 1e-9`, `p` not identified), or if the optimiser fails. `benchmarks` propagates it, as it does for `plugin_ac`.
- `true_objective(params, holdings, impact="linear", fill_noise=0.0, c=SQRT_C, intraday=0.0) -> float`: exact objective
  of a static schedule in `TrueMarket(params, impact=impact, fill_noise=fill_noise, c=c, intraday=intraday)`:
  `ac.objective` for the default market, otherwise `ac_sqrt.objective(..., intraday=intraday)` (linear impact as
  `power = 1`, `c = eta / tau`).
- `benchmarks(params: MarketParams | None = None, seed: int = 0, n_paths: int = 10000, buffer: pandas.DataFrame | None = None, impact: str = "linear", fill_noise: float = 0.0, c: float = SQRT_C, intraday: float = 0.0) -> dict[str, dict]`:
  `compare` of `{"twap": StaticSchedule(twap_holdings), "ac": StaticSchedule(optimal_holdings)}`
  (also available as `benchmark_policies(params)`), plus `"ac_sqrt": StaticSchedule(ac_sqrt.optimal_holdings(params, c,
  fill_noise, intraday=intraday))` (the true optimum) when `impact="sqrt"`, plus, when `buffer` is given, `"plugin_ac"`, `"plugin_linear_sqrt"` and
  `"plugin_power"` (each `StaticSchedule` of that plug-in's `"holdings"`), all on
  `TrueMarket(params, seed, impact, fill_noise, c, intraday)`, so on the same CRN paths. The plug-ins fit constant
  parameters and ignore `intraday`. Each entry also has `"analytic"` =
  `true_objective` of its schedule (the true-parameter `ac.objective` with the defaults), and each plug-in entry also
  has its `"estimates"` and `"se"`. With the default arguments the `twap`, `ac` and `plugin_ac` entries are unchanged.
- `decompose(c_dream, c_real, optimum) -> {"total": float, "world_model": float, "optimiser": float}`.
  Each argument is a float or an `evaluate` dict (its `"objective"` is used).
  `total = c_dream - optimum`, `world_model = c_dream - c_real`, `optimiser = c_real - optimum`,
  so `total = world_model + optimiser`.
- `batch_rollout(policy, batch_market) -> (holdings (B, N + 1), costs (B,))`: one batched episode with a batched
  policy (e.g. `ControllerBatch`). `batch_evaluate(policy, batch_market) -> dict`: `summarise` of those costs.
- `rollout`, `batch_rollout` (and `collect.rollout`) run under `torch.inference_mode()`.
