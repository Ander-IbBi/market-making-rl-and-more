# `artifacts/` — trained agents and incremental checkpoints

This folder is where the main notebook writes (and reads) training artifacts.

```
artifacts/
├── trained_agents/
│   ├── ga_ext_result_wfv_tr2_ev2_w700_pop8_gen20.pkl     ← tracked (small)
│   └── tsla_trade_cross_wfv_<hash>.pkl                    ← regenerated locally
└── checkpoints/
    ├── final_model/   ← incremental Stage-2 final-model checkpoints
    ├── ga_wfv/        ← per-generation GA snapshots
    │   └── ga_ext_result_wfv_tr2_ev2_w200_pop8_gen15.pkl  ← tracked (small)
    └── wfv_folds/     ← per-fold WFV evaluation summary
        └── wfv_fold_summary_episodewise_<hash>.pkl        ← tracked (small)
```

## What is committed to Git

Only the **small** checkpoints (a few KB each):

- `trained_agents/ga_ext_result_*.pkl` — GA results
  (`best_individual`, `best_fitness`, `log`).
- `checkpoints/ga_wfv/ga_ext_result_*.pkl` — incremental GA snapshot,
  useful to warm-start a continuation.
- `checkpoints/wfv_folds/wfv_fold_summary_*.pkl` — per-fold episode-wise
  Norm-PnL and MAP, so plots can be regenerated without re-training.

## What is *not* committed

- **Final SARSA(λ) + LCTC weights** — the fully trained pickle weighs
  ~160 MB (or ~250 MB for the extended profile), above GitHub's
  100 MB single-file limit. Re-running Stage 2 of
  `notebooks/02_market_making_agent.ipynb` regenerates it and saves it
  here automatically.

## Forcing a fresh run

The training cell short-circuits when a final-model pickle is present.
To re-train from scratch, just delete the relevant `.pkl` and re-run.
