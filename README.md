<!-- ============================================================================
  README — TSLA Market-Making Agent (SARSA(λ) + LCTC, trade-cross execution)
============================================================================ -->

<h1 align="center">TSLA Equity Market-Making Agent</h1>
<h3 align="center">SARSA(λ) + Linear Combination of Tile Codings (LCTC) with Trade-Cross Execution</h3>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/jupyter-notebook-orange" alt="Jupyter">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/status-finished-success" alt="Status: finished">
</p>

<p align="center">
  Reinforcement-learning market-maker for <strong>TSLA</strong> trained on
  <strong>Databento MBP-10</strong> order-book data (Aug 18–29, 2025)
  with a conservative <em>trade-tape crossing</em> fill model, walk-forward
  validation, and an <strong>Avellaneda–Stoikov</strong> analytical benchmark.
</p>

---

## Table of contents

1. [Project overview](#project-overview)
2. [Highlights](#highlights)
3. [Repository structure](#repository-structure)
4. [Methodology](#methodology)
5. [Results](#results)
6. [Getting started](#getting-started)
7. [Running the notebooks](#running-the-notebooks)
8. [Reproducibility notes](#reproducibility-notes)
9. [References](#references)
10. [License](#license)

---

## Project overview

This repository implements an end-to-end **reinforcement-learning market-making
pipeline** for a single liquid US equity (TSLA). The agent learns a policy that
posts two-sided limit orders on the visible book and occasionally clears
inventory with a market order. The execution model uses **trade-tape crossing**
fills (queue-last assumption): a limit order is filled only when a trade prints
on the tape at a strictly worse price, which is conservative and avoids the
optimistic "I-was-at-the-touch-so-I-filled" bias common in academic backtests.

The work follows **Spooner *et al.* (2018)** in algorithmic spirit
(SARSA(λ) with eligibility traces and Linear Combination of Tile Codings) and
adds:

- **Trade-cross execution** built from a 100 ms resampling of Databento MBP-10,
- A **walk-forward validation** (WFV) protocol with per-fold tile-coder
  recalibration (no look-ahead leakage),
- An **extended genetic algorithm** that *jointly* optimises the active feature
  mask, the rolling-window lookbacks, and the LCTC influence weights,
- A **Bayesian Online Changepoint Detection (BOCPD)** regime filter that feeds
  two extra state features (`cp_prob`, `regime_mean_return`),
- An **Avellaneda–Stoikov analytical benchmark** evaluated on the same paired
  full-day out-of-sample episodes for an apples-to-apples comparison,
- Full-day OOS evaluation with **end-of-day inventory neutralisation** applied
  identically to every strategy.

The dataset is included in compact form (≈ 56 MB Parquet, ~2.3 M rows of
100 ms book snapshots + trade extremes) so the notebooks can be run end-to-end
without re-downloading the 12.8 GB raw CSV.

## Highlights

- **Algorithm:** SARSA(λ) with replacing traces and LCTC value function
  (three tile coders: agent / market / full).
- **State features:** inventory + GA-selected subset of
  `{spread_raw, dmid_prev, imbalance, volatility, rsi, signed_volume,
  cp_prob, regime_mean_return}`.
- **Action space:** 10 discrete actions — 9 `(k_a, k_b)` visible-book
  level pairs + 1 emergency market-order action.
- **Reward:** asymmetrically dampened P&L (η = 0.6) — equation 6 of
  Spooner *et al.* (2018), so inventory aligned with adverse moves is
  penalised but favourable drift is preserved.
- **Walk-forward validation:** 4 expanding-window folds on `d1–d8`,
  `d9–d10` held out as the final test block.
- **Hyperparameter search:** WFV genetic algorithm (population × generations
  = 8 × 20) over feature mask, lookback windows, and LCTC weights.
- **Baselines:** Random, Fixed-(1,1), Fixed-(5,5), tuned Avellaneda–Stoikov.
- **Full-day OOS evaluation** with deterministic end-of-day neutralisation.

## Repository structure

```
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── Data/
│   └── tsla_trade_cross_100ms.parquet      ← canonical Parquet cache (≈ 56 MB)
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb  ← EDA (book shape, depth,
│   │                                          imbalance, intraday seasonality,
│   │                                          stationarity, correlations)
│   └── 02_market_making_agent.ipynb        ← End-to-end training, WFV-GA,
│                                              Avellaneda–Stoikov, full-day OOS
├── artifacts/
│   ├── checkpoints/
│   │   ├── final_model/                    (filled at runtime)
│   │   ├── ga_wfv/                         ← incremental GA checkpoint
│   │   └── wfv_folds/                      ← per-fold WFV summary
│   └── trained_agents/                     ← GA result (best individual)
└── docs/
    ├── market_making_project_report.pdf    ← written report
    └── images/
        ├── eda/                            ← EDA figures (PNG)
        └── results/                        ← full-day OOS figures (PNG)
```

> **Why the spaced/parenthesised folder name?**
> The on-disk folder is `Market making (RL and more)/` to match the title used
> in the original course submission. When publishing on GitHub you may rename
> the repository to `tsla-market-making-rl` (or anything URL-friendly); the
> internal layout stays the same.

## Methodology

### Data pipeline

The raw Databento **MBP-10** CSV (`tsla_mbp10_2025_18_to_29_Aug.csv`, 10
levels of depth + event-level trade tape, ≈ 12.8 GB) is processed once in
chunks, filtered to **Regular Trading Hours (RTH, 09:30 – 16:00 ET)**, and
**resampled at 100 ms intervals per trading day independently** so no synthetic
buckets are created across overnight or weekend gaps. For each 100 ms bucket
the loader stores:

- the **last book snapshot** (bid/ask prices and sizes for levels 1–5),
- **`trade_min_px` / `trade_max_px`** — minimum and maximum trade prices in the
  bucket (these drive the trade-cross execution check),
- **`n_trades`** — number of prints in the bucket.

The result is the ~ 2.3 M-row Parquet file in `Data/`.

### Trade-cross execution

A resting limit order at price `P` is filled at step `t+1` only if:

- **Bid side:** `trade_min_px[t+1] < P` (a print strictly through `P`),
- **Ask side:** `trade_max_px[t+1] > P`.

Strict inequalities encode the queue-last assumption: a trade exactly at `P`
may have been consumed by orders ahead in the queue. Trade prices are
tick-rounded before comparison to remove float32/float64 cast noise.

### Reward function

Asymmetrically dampened P&L (Eq. 6, Spooner *et al.* 2018):

$$
r_t \;=\; \Psi_{\text{ask}}(t) \;+\; \Psi_{\text{bid}}(t) \;+\; \mathrm{Inv}_t\,\Delta m_t
       \;-\; \max\!\bigl(0,\; \eta\,\mathrm{Inv}_t\,\Delta m_t\bigr),\qquad \eta = 0.6.
$$

A normalised performance metric removes the unit-of-spread bias across days:

$$
\text{Norm-PnL} \;=\; \frac{\text{Total PnL}}{\bar{s}}\qquad
(\bar{s} = \text{average bid-ask spread on the evaluation episode}).
$$

### Value function — LCTC

The action-value function is a **linear combination of three tile coders**
(Sutton & Barto §9.5, hash-based, with the action integer appended as an extra
coordinate):

$$
Q(s, a) \;=\; \frac{1}{N}\Bigl[
   \lambda_a\,\sum_i w_a[\phi_a(s,a)_i]
 + \lambda_m\,\sum_i w_m[\phi_m(s,a)_i]
 + \lambda_f\,\sum_i w_f[\phi_f(s,a)_i] \Bigr].
$$

| Coder   | Features                                   | Purpose                              |
| ------- | ------------------------------------------ | ------------------------------------ |
| Agent   | `inv`, `k_pair`                            | Inventory × joint ask/bid coupling   |
| Market  | GA-selected market features                | Microstructure conditioning          |
| Full    | `inv`, `k_pair` + same market features     | Cross-feature interactions           |

### Walk-forward validation

Four **expanding-window** folds on the eight pre-test days:

| Fold | Training days | Validation day |
| ---- | ------------- | -------------- |
| 0    | `d1–d4`       | `d5`           |
| 1    | `d1–d5`       | `d6`           |
| 2    | `d1–d6`       | `d7`           |
| 3    | `d1–d7`       | `d8`           |

Tile-coder ranges (`spread_max`, `dmid_abs`, `vol_max`, `sv_max`,
`regime_return_abs`) are **recomputed per fold from the training portion
only** — no look-ahead leakage. The final production model is then retrained on
all of `d1–d8` and evaluated on the held-out test block `d9–d10`.

### Extended WFV genetic algorithm

A single GA jointly optimises:

1. **Feature mask** — 8 booleans (≥ 3 active, uniform-crossover, bit-flip
   mutation),
2. **Lookback windows** — 4 integers in `[50, 500]` for
   `Spread_t`, `volatility`, `rsi`, `signed_volume`,
3. **LCTC weights** — 3 floats on the 2-simplex
   $(\lambda_a, \lambda_b, \lambda_f) \geq 0,\ \sum = 1$.

**Fitness = mean Norm-PnL across all WFV folds.** Each individual is evaluated
with a fresh agent re-trained per fold; lookback recomputations are cached by
lookback tuple so repeated genomes do not pay the feature-engineering cost
twice.

### Avellaneda–Stoikov benchmark

The analytical market-maker of **Avellaneda & Stoikov (2008)** is simulated on
the identical 100 ms trade-cross engine. Continuous bid/ask quotes are
tick-rounded each step around a **reservation price** that skews against
inventory; the half-spread grows with volatility, time-to-horizon, and a
closed-form term from an intensity parameter $k$. The pair $(\gamma, k)$ is
tuned by grid search on training days only and reported on the same paired
full-day OOS episodes used for the SARSA agent.

## Results

Out-of-sample evaluation runs **one complete trading-day episode** per held-out
day (`d9 = 2025-08-28`, `d10 = 2025-08-29`). Residual inventory at the close is
neutralised at the last observed half-spread cost. All baselines are evaluated
on **the same paired episodes**.

<p align="center">
  <img src="docs/images/results/oos_fullday_all_strategies.png" alt="Full-day OOS — all strategies" width="80%"/>
</p>
<p align="center"><em>Total PnL, Norm-PnL and Mean Absolute Position (MAP) on the
two held-out days, per strategy.</em></p>

<p align="center">
  <img src="docs/images/results/oos_fullday_intraday_d9_2025-08-28.png" alt="Intraday d9" width="80%"/>
  <br/>
  <img src="docs/images/results/oos_fullday_intraday_d10_2025-08-29.png" alt="Intraday d10" width="80%"/>
</p>
<p align="center"><em>Intraday equity curves and inventory paths on the two
held-out days for the trained agent (zoomed view).</em></p>

<p align="center">
  <img src="docs/images/results/oos_fullday_intraday_all_d9_2025-08-28.png" alt="Intraday all strategies d9" width="80%"/>
  <br/>
  <img src="docs/images/results/oos_fullday_intraday_all_d10_2025-08-29.png" alt="Intraday all strategies d10" width="80%"/>
</p>
<p align="center"><em>Same intraday view comparing every strategy
(Random, Fixed-(1,1), Fixed-(5,5), Avellaneda–Stoikov, SARSA+LCTC).</em></p>

> The full numerical summary table (per-strategy total PnL, Norm-PnL, MAP,
> fill counts, end-of-day neutralisation cost, etc.) is printed at the end of
> [`notebooks/02_market_making_agent.ipynb`](notebooks/02_market_making_agent.ipynb)
> and reproduced in the written report
> ([`docs/market_making_project_report.pdf`](docs/market_making_project_report.pdf)).

### EDA highlights

Selected figures from `notebooks/01_exploratory_data_analysis.ipynb`:

<p align="center">
  <img src="docs/images/eda/midprice_by_day.png" alt="Mid-price per day" width="80%"/>
</p>
<p align="center"><em>Mid-price for each trading day in the sample (RTH only).</em></p>

<p align="center">
  <img src="docs/images/eda/intraday_seasonality.png" alt="Intraday seasonality" width="80%"/>
</p>
<p align="center"><em>Intraday U-shape in spread and trade activity (typical
open/close concentration).</em></p>

<p align="center">
  <img src="docs/images/eda/depth_imbalance.png" alt="Depth imbalance" width="60%"/>
  <img src="docs/images/eda/correlation_matrix.png" alt="Correlation matrix" width="60%"/>
</p>

## Getting started

### Prerequisites

- **Python 3.10+** (tested on 3.10 – 3.13)
- ~ 4 GB of free RAM for the full Parquet load (the dataset is ~ 56 MB but the
  in-memory feature-engineered frame is wider)
- A working **Jupyter** installation (Jupyter Lab, Jupyter Notebook, or
  VS Code's Jupyter integration)

### Install

```bash
git clone https://github.com/Ander-IbBi/market-making-rl-and-more.git
cd market-making-rl-and-more
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Quick smoke test

```python
import pandas as pd
df = pd.read_parquet("Data/tsla_trade_cross_100ms.parquet")
print(df.shape, df["bid_p1"].notna().mean())
```

You should see roughly `(2_300_000, ~40)` rows × columns and a non-null
fraction close to 1.

## Running the notebooks

The two notebooks are designed to be run **in order**:

1. **`notebooks/01_exploratory_data_analysis.ipynb`**
   Self-contained EDA. Reads the Parquet directly and reproduces every figure
   under `docs/images/eda/`.

2. **`notebooks/02_market_making_agent.ipynb`**
   End-to-end pipeline:

   - data load + feature engineering (`add_market_features`),
   - chronological split + per-fold tile-coder calibration,
   - extended WFV-GA (`8 × 20` by default — set `WFV_GA_GENERATIONS = 1` for a
     quick smoke test),
   - WFV fold training (Stage 1) + final-model training on `d1–d8` (Stage 2),
   - Avellaneda–Stoikov tuning + paired evaluation,
   - full-day OOS evaluation on `d9–d10` with end-of-day neutralisation,
   - baselines + final summary table.

> **Working directory.** The notebook auto-detects the repo root by walking up
> parent folders until it finds `Data/`. Just open it in a Jupyter session
> rooted anywhere inside this repo; the working directory is set automatically.

### Training time (rough order of magnitude)

| Stage                                           | Approx. wall-clock on a modern laptop CPU |
| ----------------------------------------------- | ----------------------------------------- |
| EDA notebook (end-to-end)                       | 1 – 3 min                                 |
| Extended WFV-GA (`8 × 20`, default settings)    | several hours                             |
| WFV fold training (4 folds)                     | several hours                             |
| Final model on `d1–d8` (1 600 episodes × 18 k)  | several hours (overnight profile)         |
| Full-day OOS evaluation + baselines             | a few minutes                             |

For a *fast iteration*, set `WFV_GA_GENERATIONS = 1`, `N_TRAIN_EPISODES = 50`,
and `WINDOW_SIZE = 2_000` near the top of Section 6.

## Reproducibility notes

- All random number generators are seeded (`SEED = 42`) — `numpy.random`,
  Python's `random`, and the per-episode environment RNG.
- **Per-fold leakage:** tile-coder ranges, BOCPD scales, and feature
  normalisation are computed using **only the training portion of each WFV
  fold**. The held-out test block (`d9–d10`) is touched **once**, at the end,
  for reporting.
- **Checkpoints.** The notebook writes incremental checkpoints to
  `artifacts/checkpoints/{final_model,ga_wfv,wfv_folds}/`. If the final model
  pickle already exists in `artifacts/trained_agents/`, training is skipped
  and weights are loaded. Delete the relevant `.pkl` to force a fresh run.
- **Trained-agent weights are *not* committed.** The final SARSA(λ)+LCTC
  weights pickle is ≈ 160 MB (or ≈ 250 MB for the extended profile), above
  GitHub's 100 MB single-file limit. Re-running Stage 2 reproduces it, and
  the notebook will save it to `artifacts/trained_agents/` automatically.
- **GA checkpoints are committed** because they are tiny (a few KB) and let a
  reviewer warm-start a GA continuation without re-running the previous
  generations.

## References

- A. Avellaneda & S. Stoikov, *High-frequency trading in a limit order book*,
  **Quantitative Finance** 8(3), 217–224 (2008).
- T. Spooner, J. Fearnley, R. Savani, A. Koukorinis, *Market Making via
  Reinforcement Learning*, **Proc. AAMAS** (2018).
- R. P. Adams & D. J. C. MacKay, *Bayesian Online Changepoint Detection*,
  arXiv:0710.3742 (2007).
- R. S. Sutton & A. G. Barto, *Reinforcement Learning: An Introduction*,
  2nd ed., MIT Press (2018) — especially §9.5 (tile coding) and §12 (eligibility
  traces).

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE)
for full text.

> Market data is sourced from **Databento** under their licensing terms. Only
> a derived, aggregated 100 ms snapshot product is included in `Data/`. If you
> intend to redistribute the raw tick-level CSV, please consult Databento's
> data license first.

---

<p align="center">
  Built as a portfolio piece extending coursework on reinforcement learning and
  market microstructure. Comments, issues, and pull requests are welcome.
</p>
