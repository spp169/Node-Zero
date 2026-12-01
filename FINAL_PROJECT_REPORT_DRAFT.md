# Node Zero — Final Distributed Deep Learning Research Report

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

**Team:** Ved Patel, Shiv Patel, Tirth Patel  
**Course:** Distributed Deep Learning · Fall 2026  
**Evidence cutoff:** December 1, 2026. New December 1 learning-rate jobs are reported as submitted/pending at the last available Slurm check, not as completed results.

## Abstract

Node Zero investigates whether a distributed multimodal Transformer using historical price features and frozen financial-news representations can improve historical stock ranking and scale efficiently on multiple GPUs. The final V7 pipeline operates over a fixed 125-stock research universe, 120-session price windows with 16 market features, and cached 768-dimensional FinBERT news representations. Models were trained using PyTorch DistributedDataParallel (DDP) on 4–16 NVIDIA A100 GPUs at NERSC Perlmutter. The six-checkpoint large-model ensemble returned −12.52% in the exploratory 2022 validation Top-20 portfolio simulation, compared with SPY −18.99%, but returned −17.77% in the frozen 2023 held-out simulation, versus SPY +25.35%. The project therefore demonstrates a functioning multimodal and distributed-research system, **not a successful out-of-sample trading strategy**. Repeated fixed-global-batch training achieved a measured 2.971× 4-to-16 GPU throughput speedup (approximately 74.3% parallel efficiency), illustrating the distinct systems outcome.

## 1. Research question

Can financial-news embeddings improve the cross-sectional ranking of stocks over market-only inputs while allowing the forecasting model to scale across a multi-node GPU cluster? The project has two separable criteria: model-quality evidence (return error and daily rank correlation) and distributed-systems evidence (throughput, memory and parallel scaling). Investment profitability is not a proxy for GPU efficiency.

## 2. Data and methodology

The V7 study uses a processed 125-ticker universe with 120 historical trading sessions and 16 price/market features per stock. Financial news is represented with **frozen FinBERT** embeddings of dimension 768. These are precomputed representations, rather than end-to-end finetuning of FinBERT during V7 training. The model combines a Transformer market encoder with gated news features to produce next-session return and ranking signals. Its training objective combines return prediction with relative-return and cross-sectional ranking losses. The relation input is currently zero-valued; no learned company graph is demonstrated.

Chronological evaluation splits are:
- Training: 2,868 trading-date examples, 2010–2021.
- Validation: 246 dates in 2022, used for exploratory model/checkpoint selection.
- Frozen held-out test: 245 signal dates in 2023.

The 2023 test was evaluated using six previously frozen checkpoints with recorded hashes. The test must not be reused for choosing a new model or strategy. The fixed 125-ticker universe can induce survivorship bias. Source-reported news timestamps and the simulated price/transaction conventions have known limitations. A 4 PM New York news cutoff is an approximation, not an independently audited publish-time guarantee.

## 3. Distributed systems implementation

Node Zero uses **PyTorch DistributedDataParallel and NCCL** to train the model on NERSC Perlmutter. Each rank processes a portion of the training workload and synchronizes gradients. Experiments varied the GPU count and distinguished fixed-per-GPU-batch throughput from fixed-global-batch scaling.

### 3.1 Fixed batch per GPU (not strong scaling)

| GPUs | Training stock targets per second | 4-GPU-relative speedup |
|---:|---:|---:|
| 4 | 4,123.2 | 1.000× |
| 8 | 8,171.8 | 1.982× |
| 16 | 16,050.2 | 3.893× |

The 4-to-16 GPU efficiency was reported as 97.3%. Since total batch size increases with GPU count, this demonstrates scale-out throughput rather than strict fixed-work strong scaling.

### 3.2 Repeated fixed-global-batch training

| GPUs | Mean trading-date examples per second |
|---:|---:|
| 4 | 49.99 |
| 8 | 92.84 |
| 16 | 148.53 |

These are three-seed results, global batch 16, with warmup excluded. The 4-to-16 speedup was **2.971×**, corresponding to approximately **74.3% parallel efficiency**.

### 3.3 Inference and utilization

The six-checkpoint ensemble produced 6.278, 18.168 and 30.657 full-ensemble requests/second on 1, 4 and 8 GPUs respectively. The 8-GPU result was 4.883× the 1-GPU rate, with checkpoint loading excluded from timing. Four-GPU `nvidia-smi` sampling previously measured 91.77% mean GPU utilization across 1,560 samples; this includes non-training intervals and cannot be generalized to all 16 GPU ranks.

Two further profiling jobs completed on December 1: 4-GPU utilization job 62340204 (7m15s) and 16-GPU short-profile job 62340282 (1m07s). No new specific profile figure from these jobs is claimed here because their result files have not been inspected.

## 4. Model-quality findings

### 4.1 Financial-news ablation

Six-seed mean checkpoint-selected 2022 validation Spearman IC:
- Price only: **0.038352**.
- Price and FinBERT news: **0.038408**.
- Average difference: **+0.000056**; the news model improved in only **3 of 6 seeds**.

The small and inconsistent measured difference does not establish a robust news advantage. It is not a probability forecast or evidence of profitable news-based trading.

### 4.2 Model depth and extended training

The controlled four-GPU short-run depth comparison measured throughput of 74.933, 38.073 and 26.252 trading dates/second for 6-, 12- and 18-layer networks respectively (one seed, 12 short epochs with a step cap). Peak allocated PyTorch memory increased with depth. Separately, the full 16-GPU comparison of 6 versus 18 layers used two seeds and 30 complete epochs; it measured the speed–model-capacity tradeoff, with validation IC variation across seeds. These two depth studies should not be combined as if they were matched 4-to-16 GPU scaling runs.

Four prior extended-training studies compared the first 30 with 45 epochs and did not improve their best validation IC beyond epoch 30. The new 90-epoch comparison is a separate experiment and must be treated as pending until its full logs have passed validation.

### 4.3 Frozen held-out portfolio evaluation

The ensemble portfolio uses long-only Top 20 selection, daily rebalancing, next-open execution and 10-basis-point one-way transaction costs. The 2022 and 2023 outcomes were:

| Historical strategy | 2022 validation | 2023 held-out |
|---|---:|---:|
| V7 ensemble Top 20 | −12.52% | **−17.77%** |
| SPY | −18.99% | **+25.35%** |

The V7 ensemble beat SPY by 6.47 percentage points in the selected 2022 validation comparison but **underperformed SPY by 43.12 percentage points** in the 2023 held-out test. The frozen test therefore did not validate the trading hypothesis. The website also provides a separate 58-day paper replay; its −0.35% result is a different strategy and time span and must not be confused with the full-year Top-20 evaluation.

## 5. Latest learning-rate sensitivity study (awaiting results)

The experiment controls the market-branch learning rate at 0.0003 and compares news-branch rates of **0.0001** (separate) versus **0.0003** (equal). The model remains at 12 Transformer layers, hidden size 768, eight heads and 16 GPUs.

- Already completed: paired 30-epoch runs for seeds 42 and 123 (Slurm 62337305, 62337307, 62337308, 62337319).
- Submitted and pending at last check: paired 30-epoch runs for seeds 7, 17 and 101 (62340567–62340573, corresponding exact IDs in the handoff).
- Submitted and pending at last check: two 90-epoch seed-42 runs (62340574, 62340575).

A new validator, `scripts/summarize_v7_final_20261201.py`, checks exact run IDs and complete per-epoch JSONL metrics before producing CSVs. There are **no verified results from the eight new jobs in this report**.

## 6. Demonstration application and scope

The Streamlit application includes a frozen historical portfolio replay with selectable signal dates and hypothetical starting capital, historical stock rank analysis, distributed GPU benchmarking plots, rule-based headline and IPO sensitivity scenarios, dated on-demand market research, and an optional **local Gemma 3 1B** explanation through Ollama. The financial-news scenario wording is not learned V7 causal inference, and the IPO calculator is not a trained issuer-valuation model. News aggregator headlines and source-reported dates can be stale or incorrect, so claims about a real issuer's IPO must be verified against official filings. The application does not connect to a brokerage or submit trades.

The portable demo uses `demo_data/v7_frozen_2023` and `scripts/Node_Zero.py`. Full training and checkpoint evaluation additionally require local datasets, weights and a compatible Perlmutter environment.

## 7. Limitations

The primary limitations are survivorship bias from the fixed research universe, incomplete corporate-action verification, approximate publication-time alignment, mismatched close-to-close prediction versus next-open portfolio execution, a zero-valued rather than trained graph feature, validation-time checkpoint-selection effects, and failure of the final historical portfolio strategy to generalize. The demo's on-demand research and IPO features must be presented separately from V7 learned forecasting.

## 8. Conclusion

Node Zero achieved its engineering goal of building and benchmarking a functional distributed multimodal-learning research pipeline. It produced measured training and inference scaling evidence and a reproducible frozen historical evaluation. Its investment-performance hypothesis was **not supported by the independent 2023 test**. The final contribution is a transparent case study of multi-node deep-learning execution, evaluation discipline and real forecasting limitations.

## Reproducibility and source of record

See `README.md`, `DEMO_README.md`, `FINAL_RELEASE_CHECKLIST.md`, `FINAL_HANDOFF_2026_12_01.md`, `results/v7_scaling/`, `v7_final_evaluation_freeze.json`, `scripts/train_v7_ddp.py`, and `slurm/v7_*.sbatch`. Numerical claims above are drawn from those existing project records; final GPU numbers will be appended only after terminal Slurm status and metrics are verified.

**Draft status:** This report is substantively complete for the measurements currently published, but the latest eight jobs and final team release gate remain unresolved.
