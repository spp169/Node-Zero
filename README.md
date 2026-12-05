# Node Zero — Distributed Historical Financial Research

## December 5, 2026 — matched architecture and momentum results

The smaller V7 experiment (4 layers, hidden 256, 16 A100 GPUs, 12 epochs, six matched seeds) is separate from V7 Large and the frozen 2023 test.

| Strategy | 2022 mean daily rank IC |
|---|---:|
| 5-day momentum | 0.001319 |
| 20-day momentum | 0.010706 |
| 60-day momentum | 0.013065 |
| Price-only Transformer | 0.032859 |
| Price + news | 0.033098 |
| Price + news + graph | 0.036610 |

The Transformer values are averages of best validation-epoch IC across seeds. Momentum uses the same validation dates and next-day return target, but historical endpoint eligibility can change the stock subset. Adding news improved 3/6 seeds; adding graph to the news model improved 5/6 (mean paired difference +0.003512; unadjusted exact sign-flip p = 0.06250). These findings are exploratory, not proof of significance or trading profitability.

- [Six-seed baseline evidence](experiments/v7_price_baseline/)
- [Three-model comparison and statistical limitations](results/v7_scaling/three_model_ablation_20261205.md)
- [Reproduced momentum baseline](results/v7_scaling/momentum_baseline_20261205.md)

The original frozen 2023 V7 Large Top-20 return remains −17.77% versus SPY +25.35%. No new test evaluation was performed. The graph extension is implemented separately in `nodezero_v7/graph_model.py`; references below to a zero-valued graph placeholder concern the earlier architecture.

---

## Final verified learning-rate findings — December 1, 2026

**Status:** All 12 of 12 runs passed the complete-epoch log validator and the eight new Slurm jobs finished with exit code `0:0`. The two paired CSVs in `results/v7_scaling/` reproduce the validated terminal output (2022 validation only):

- [Five paired seeds, 30 epochs](results/v7_scaling/final_lr_pairs_30epoch_20261201.csv)
- [Paired seed-42 runs, 90 epochs](results/v7_scaling/final_lr_pairs_90epoch_20261201.csv)

The price branch used learning rate **0.0003** in both variants; the news branch used **0.0003** (equal) or **0.0001** (separate). The V7 Large configuration used 12 Transformer layers, hidden dimension 768, eight heads, 16 GPUs and no training step cap.

| Seed | Equal LR: best validation IC | Separate LR: best validation IC | Separate − equal |
|---:|---:|---:|---:|
| 7 | 0.041998 | 0.038263 | −0.003736 |
| 17 | 0.039131 | 0.034523 | −0.004608 |
| 42 | 0.038569 | 0.043052 | +0.004483 |
| 101 | 0.031770 | 0.037839 | +0.006069 |
| 123 | 0.042773 | 0.034261 | −0.008512 |
| **Mean** | **0.038848** | **0.037588** | **−0.001261** |

**Interpretation:** The separate-learning-rate variant won 2 of the 5 paired seeds. The mean paired IC difference was −0.001261 (separate minus equal). This does **not** support a consistent benefit from reducing the news learning rate. Differences vary across seeds and the study was exploratory; do not claim statistical significance or real-world trading profitability.

**Longer training:** At seed 42, the best IC values after training to 90 epochs were **identical** to the previously measured 30-epoch maxima: 0.038569 (equal LR) and 0.043052 (separate LR). Neither 90-epoch run improved the best achieved validation IC. A 90-epoch run is a separate training run, **not** a continuation of the earlier 30-epoch checkpoint. Further run details (best epoch, throughput, GPU memory, and first-30-vs-after-30) are in the generated `final_lr_all_verified_20261201.csv` on Perlmutter and have **not** yet been published or individually reviewed in this repository.

**The frozen 2023 evaluation is unchanged:** Top-20 −17.77% versus SPY +25.35%. This LR work is strictly a 2022 checkpoint-selected validation study and is not grounds for revisiting model selection on the 2023 held-out set.


> **December 1 status update (from Slurm `sacct -X`):** All eight final jobs `62340567`, `62340568`, `62340569`, `62340570`, `62340571`, `62340573`, `62340574`, and `62340575` are **COMPLETED, ExitCode 0:0**. `squeue -u "$USER"` was empty. Six 30-epoch jobs ran about 13.5 minutes each and two 90-epoch jobs about 40 minutes each. **Model metrics are not yet extracted or validated; conclusions remain pending until the JSONL data are audited.** This status update supersedes earlier notes below describing these jobs as pending.

---

## December 1, 2026 — Final training and handoff update

**Current verified state:** The 4-GPU utilization profiler (job `62340204`)
and 16-GPU profiling run (job `62340282`) both completed.
The four original 30-epoch learning-rate runs (seeds 42 and 123)
also completed. Eight *additional* 16-GPU training jobs
(`62340567`–`62340575`, excluding unused job ID `62340572`)
were **submitted and pending** at the last observed queue check.
No new validation IC or GPU-utilization measurement is claimed yet.

**[FINAL_HANDOFF_2026_12_01.md](FINAL_HANDOFF_2026_12_01.md)** is the
step-by-step handoff: verified job IDs, collection commands, paired
30-/90-epoch study design, curated Git publishing, teammate GPU
coordination, and final-project evidence checks. Run
`python scripts/summarize_v7_final_20261201.py` on Perlmutter **only
after obtaining this documentation branch and after jobs finish**;
it validates the twelve selected logs and creates small result CSVs.
The older `scripts/summarize_v7_lr_16gpu.py` covers the original
four jobs only.

**Final academic deliverables:** [Research report draft](FINAL_PROJECT_REPORT_DRAFT.md) · [15-minute speaking notes](FINAL_PRESENTATION_SPEAKER_NOTES.md) · [Final release audit runner](scripts/final_release_audit.sh). The PowerPoint draft is available as a separate downloadable artifact and is not yet part of the Git repository. New LR findings must not be added until the actual jobs complete and the CSVs pass validation.

The frozen 2023 held-out Top-20 result is unchanged (**−17.77%**,
versus SPY **+25.35%**). All new learning-rate comparisons use 2022
validation; do not revisit 2023 to select a new model.

## V7 Distributed Training and Portfolio Research

**Release status, November 30, 2026:** Six V7 Large checkpoints have
completed training; the 2023 held-out evaluation is frozen and complete.
Distributed benchmarks and a local Streamlit/Gemma research demonstration
are available. Additional model-depth comparisons are queued separately.

**See [DEMO_README.md](DEMO_README.md) for the authoritative release
summary and setup instructions.**

**Original feedback audit:** [PROJECT_FEEDBACK_STATUS.md](PROJECT_FEEDBACK_STATUS.md).
**Current/2026 market research:** [CURRENT_MARKET_RESEARCH.md](CURRENT_MARKET_RESEARCH.md).
**Final controlled GPU jobs:** [FINAL_GPU_EXPERIMENTS.md](FINAL_GPU_EXPERIMENTS.md).
**Final release gates:** [FINAL_RELEASE_CHECKLIST.md](FINAL_RELEASE_CHECKLIST.md). Earlier sections below preserve
the chronological November 27 development record; statements about
pending experiments or reserved test data describe the status *at that
point in development*, not the current release.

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

The 2023 period was reserved at this development stage; the frozen final evaluation was subsequently completed on November 27, as documented below.

### Multi-Seed Experiments

Five additional large-model 16-GPU jobs were submitted and subsequently completed on November 27:

| Seed | Slurm Job |
|---|---|
| 7 | 62114743 |
| 123 | 62114744 |
| 2026 | 62114745 |
| 314 | 62114746 |
| 2718 | 62114747 |

These jobs completed successfully; the six-seed validation comparison is documented below.

### Historical development next steps (subsequently completed)

The five items originally planned here have been superseded by the six-seed
results, 2023 final evaluation, distributed benchmarks and portable demo
reported below and in [DEMO_README.md](DEMO_README.md).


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
and ensemble development used validation information. This statement described the validation stage on November 27. The frozen 2023
held-out test was subsequently completed once, as documented below.

Reproducibility:
- scripts/build_v7_rank_ensemble.py
- slurm/v7_multiseed_portfolios.sbatch
- scripts/backtest_v6_portfolio_v2.py

### Final Held-Out Evaluation — 2023

**Completed November 27, 2026. Slurm job: 62127710.**

The final test used the six V7 Large checkpoints frozen in
`v7_final_evaluation_freeze.json` before test evaluation.

All six checkpoint SHA-256 verifications passed. Each model
generated 29,890 predictions covering 245 test signal dates.

The portfolio used equal-weight daily percentile-rank ensembling,
long-only Top 20 selection, daily rebalancing, next-open execution,
and 10 bps one-way transaction costs.

| Metric | 2022 Validation | 2023 Held-Out Test |
|---|---:|---:|
| Ensemble Top 20 return | -12.52% | -17.77% |
| SPY return | -18.99% | +25.35% |
| Equal-weight eligible return | -18.21% | +32.90% |
| Ensemble maximum drawdown | -20.58% | -26.62% |
| Ensemble Sharpe (zero risk-free rate) | -0.391 | -1.561 |

The ensemble outperformed SPY by 6.47 percentage points in
2022 validation but underperformed it by 43.12 percentage points
in the 2023 held-out evaluation.

**Conclusion:** The promising validation portfolio result did not
generalize to the held-out period. The project demonstrates a
working distributed multimodal learning pipeline, but does not
establish out-of-sample trading profitability.

The test results will be retained unchanged. Further diagnostics
may investigate model behavior and simulator assumptions, but
2023 will not be reused for selecting a revised final strategy.

Evaluation output:
`runs/portfolio_test/v7_frozen_2023/ensemble_top20/summary.json`

The large checkpoints, datasets, and full generated results
remain on Perlmutter and are not stored directly in Git.

## Final demo and research results

See [DEMO_README.md](DEMO_README.md) for setup, datasets, GPU measurements, evaluation results, and presentation details.
