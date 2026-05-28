# `Data/` — 100 ms TSLA order-book + trade cache

This folder holds the canonical Parquet cache used by both notebooks.

## File

- **`tsla_trade_cross_100ms.parquet`** — ~56 MB, ~2.3 M rows.

## How it was built

Source: a **Databento MBP-10** CSV (`tsla_mbp10_2025_18_to_29_Aug.csv`,
~12.8 GB), which covers 10 levels of the TSLA order book plus event-level
trade prints for Aug 18 – Aug 29, 2025.

The build pipeline (run **once**, in
`notebooks/02_market_making_agent.ipynb`, Section 1) does:

1. Chunked CSV read with `pyarrow` / `pandas`.
2. Filter to **Regular Trading Hours** (09:30 – 16:00 ET).
3. **Per-day independent resampling** at 100 ms (no synthetic buckets across
   overnight / weekend gaps).
4. For each 100 ms bucket store:
   - the *last* book snapshot (`bid_p1..5`, `ask_p1..5`, `bid_v1..5`,
     `ask_v1..5`),
   - **`trade_min_px` / `trade_max_px`** — min and max trade prices in the
     bucket (drives the trade-cross execution check),
   - **`n_trades`** — number of trades in the bucket.
5. Save to Parquet.

On subsequent runs the loader picks the Parquet up directly — no re-build.

## Column glossary

| Column                       | Description                                                  |
| ---------------------------- | ------------------------------------------------------------ |
| `ts_event` (index)           | UTC timestamp, 100 ms bucket end                             |
| `bid_p1 … bid_p5`            | Best bid prices for visible levels 1..5 (USD)                |
| `ask_p1 … ask_p5`            | Best ask prices for visible levels 1..5 (USD)                |
| `bid_v1 … bid_v5`            | Resting volumes (shares)                                     |
| `ask_v1 … ask_v5`            | Resting volumes (shares)                                     |
| `trade_min_px`               | Min trade price in the bucket (`NaN` if no trades)           |
| `trade_max_px`               | Max trade price in the bucket (`NaN` if no trades)           |
| `n_trades`                   | Number of trade prints in the bucket                         |

All prices are in USD, sizes in shares. Empty book levels and empty trade
buckets are encoded as `NaN`.

## Licensing

The raw tick-level CSV is licensed by **Databento** and is **not** included
in this repository. Only this derived, aggregated 100 ms product is shipped.
If you intend to redistribute the raw CSV, please consult Databento's data
license first.
