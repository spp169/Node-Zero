# Graph vs. no graph: matched-seed 16-GPU V7 ablation (2022 validation)

**Final consolidated output, December 2, 2026**. IC values are displayed to six decimal places; paired differences come from the full-precision Perlmutter extraction, so recomputing a difference from the two displayed rounded columns can differ by 0.000001. Raw full-precision metrics and job logs remain in Perlmutter scratch and have not been committed to Git.

| Seed | Graph best 2022 validation Spearman IC | No graph best IC | Graph − no graph | Training epochs | Graph Slurm | No-graph Slurm |
|---:|---:|---:|---:|---:|---|---|
| 7 | 0.033509 | 0.032235 | 0.001274 | 12 / 12 | COMPLETED (`62389868`) | COMPLETED (`62389869`) |
| 17 | 0.029393 | 0.029609 | -0.000217 | 12 / 12 | COMPLETED (`62389871`) | COMPLETED (`62389874`) |
| 42 | 0.031318 | 0.026069 | 0.005248 | 12 / 12 | COMPLETED (`62389875`) | COMPLETED (`62419262`) |
| 123 | 0.041531 | 0.040446 | 0.001085 | 12 / 12 | COMPLETED (`62419264`) | COMPLETED (`62419265`) |
| 101 | 0.043317 | 0.035552 | 0.007766 | 12 / 12 | FAILED_MONITORING (`62450850`) | COMPLETED (`62450851`) |
| 2026 | 0.040592 | 0.034675 | 0.005918 | 12 / 12 | COMPLETED (`62450852`) | FAILED_MONITORING (`62450853`) |

**Summary:** Mean graph IC **0.036610**, mean no-graph IC **0.033098**, mean matched difference **+0.003512**. Graph higher in **5 of 6** matched seeds. Relative mean-IC change: **+10.6%** (0.003512 / 0.033098, calculated from the displayed rounded mean values). The relative figure is **not** a percentage return or an investment performance improvement.

**Critical caveats:**
- This is a smaller experimental architecture (4 layers, hidden 256, 16 GPUs; 12 epochs with a 120-training-step cap per epoch), **not** the six-checkpoint V7 Large (12 layers/768 hidden) frozen 2023 evaluation.
- Each reported IC is the **best observed value over the 12 validation epochs**. This is a 2022 validation comparison used for checkpoint selection, not a fresh held-out test, proof of statistical significance, nor evidence of trading profitability.
- All 12 model variants recorded all 12 training epochs. **Two Slurm jobs had nonzero exit codes due to separate strict GPU monitoring quality checks**: graph seed 101 job `62450850` (sample count discrepancies and sampling gaps), and no-graph seed 2026 job `62450853` (sample count discrepancies). Those jobs remain **FAILED** in Slurm, although epoch metrics were written. Do not classify their GPU utilization reports as valid; no failure of the training loop was seen in the provided final logs.
- `graph_model.py` isolates graph-enabled behavior from the original frozen V7 class so these findings do not alter the 2023 evaluation (Top20 −17.77% vs SPY +25.35%). No new frozen test is being claimed.
- Six seeds are exploratory; the differences may be sensitive to model initialization and validation selection. The graph interpretation should be phrased as **suggestive evidence within the 2022 validation experiment**.

**Reproduction pointers:** `results/v7_scaling/graph_ablation_6seed_20261202.csv`; experimental training scripts `scripts/train_v7_graph_ddp.py`, `slurm/v7_graph_16gpu_ablation.sbatch`, and `slurm/v7_no_graph_16gpu_ablation.sbatch`. Newer seed 101/2026 scripts were generated under Perlmutter scratch `$SCRATCH/Node-Zero-extra-final-gpu/final_gpu_jobs`; the old four-seed runs used `$SCRATCH/Node-Zero-graph-overnight/overnight_jobs`.
