# Node Zero - Distributed Multimodal Financial Forecasting

---

## V7 Distributed Training and Portfolio Research

**Updated November 27, 2026 — V7 implemented, multi-seed experiments pending.**

### What We Implemented

Node Zero V7 is a distributed multimodal financial forecasting system.

- Historical stock prices: 125 tickers, 120-day windows, 16 features.
- News: FinBERT embeddings with 768 dimensions.
- Architecture: Price Transformer with gated news fusion.
- Training objectives: Return prediction, relative-return loss, and cross-sectional ranking loss.
- Distributed training: 4, 8, and 16 NVIDIA A100 GPUs on NERSC Perlmutter.
- Evaluation: RMSE, daily Spearman IC, ranking spread, throughput, and GPU memory.
- Portfolio simulator: Top 10 and Top 20 strategies compared with SPY, QQQ, VTI, VOO, and equal-weight stocks.

The company-relation graph currently uses a zero-valued placeholder.

### Distributed Training Results

| GPUs | Training Throughput | Peak GPU Memory |
|---|---:|---:|
| 4 | 12,815 targets/sec | 10.64 GiB |
| 8 | 22,665 targets/sec | 5.64 GiB |
| 16 | 34,477 targets/sec | 3.08 GiB |

Standard model: 8 Transformer layers, hidden size 512.

The large model uses 12 layers, hidden size 768, and 16 GPUs. It completed 30 epochs in 13 minutes 40 seconds, reaching approximately 16,145 targets/sec with 7.22 GiB peak GPU memory per GPU.

### Best Large-Model Validation Results

| Metric | Result |
|---|---:|
| Best epoch | 27 |
| Spearman IC | +0.04305 |
| One-day return RMSE | 0.030185 |
| Top 10 portfolio return | -31.56% |
| Top 20 portfolio return | -21.04% |
| Top 20 maximum drawdown | -25.03% |

### 2022 Exploratory Portfolio Backtest

All results use the 2022 validation split, 246 sessions, and 10 bps one-way transaction costs.

| Strategy | Simulated Return |
|---|---:|
| V6 FinBERT Top 20 | -55.43% |
| V7 News without ranking Top 20 | -28.71% |
| V7 No-news with ranking Top 20 | -26.09% |
| V7 Standard FinBERT + ranking Top 20 | -24.08% |
| V7 Large FinBERT + ranking Top 20 | -21.04% |
| SPY | -18.99% |
| QQQ | -33.33% |
| Equal-weight eligible stocks | -18.21% |

V7 Large improved 34.39 percentage points over the original V6 Top 20 simulation, but it did not outperform SPY or the equal-weight baseline.

### Data Integrity and Limitations

- Training data: 2010–2021.
- Validation data: 2022.
- Reserved held-out test data: 2023.
- Eligibility audit: Zero differences between original and history-only stock eligibility across both 2022 and 2023 evaluation dates.
- The fixed 125-stock universe introduces survivorship bias.
- News uses source-reported timestamps with a 4 PM New York cutoff.
- Price adjustments and corporate actions have not been fully audited.
- The model predicts close-to-close returns while the simulator trades next-open to following-open.
- Results are exploratory historical simulations, not live trading results.

### Reproducibility

Key implementation files:

- `nodezero_v7/model.py`
- `scripts/train_v7_ddp.py`
- `scripts/export_v7_predictions.py`
- `scripts/summarize_v7.py`
- `scripts/backtest_v6_portfolio_v2.py`
- `slurm/v7_*.sbatch`

The 2023 test period remains reserved for final evaluation after the model and portfolio strategy are frozen.

### Multi-Seed Experiments

Five additional large-model 16-GPU jobs were submitted on November 27:

| Seed | Slurm Job |
|---|---|
| 7 | 62114743 |
| 123 | 62114744 |
| 2026 | 62114745 |
| 314 | 62114746 |
| 2718 | 62114747 |

The jobs are submitted sequentially through Slurm dependencies. These experiments will help measure variability across random seeds.

### Next Steps

1. Analyze large-model reproducibility across seeds.
2. Complete distributed scaling and profiling analysis.
3. Finalize portfolio evaluation assumptions.
4. Run the reserved 2023 held-out evaluation.
5. Integrate the final model and results into the Node Zero demonstration.


### V7 Six-Seed Results — November 27, 2026

Six V7 Large models (12 Transformer layers, 768 hidden dimensions)
completed 30 training epochs each on 16 Perlmutter A100 GPUs.

Seeds: 42, 7, 123, 2026, 314, 2718.

- Mean best 2022 validation Spearman IC: +0.038408
- Standard deviation across seeds: 0.003230
- All six seeds achieved positive peak validation IC.
- Mean individual Top 20 simulated return: -21.68%.
- Standard deviation of individual Top 20 returns: 6.41 percentage points.

An equal-weight six-model percentile-rank ensemble achieved:

| Strategy | 2022 Simulated Return |
|---|---:|
| V6 FinBERT Top 20 | -55.43% |
| V7 Large six-seed ensemble Top 20 | -12.52% |
| SPY | -18.99% |
| VTI | -20.36% |
| QQQ | -33.33% |
| VOO | -18.98% |
| Equal-weight eligible stocks | -18.21% |

The ensemble's maximum drawdown was -20.58%, and its reported
zero-risk-free-rate Sharpe ratio was -0.391.

These are exploratory 2022 validation results. Both checkpoint selection
and ensemble development used validation information. The 2023 held-out
test has not yet been used to evaluate the final strategy.

Reproducibility:
- scripts/build_v7_rank_ensemble.py
- slurm/v7_multiseed_portfolios.sbatch
- scripts/backtest_v6_portfolio_v2.py
