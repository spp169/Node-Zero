# Tirth — Node Zero contribution handoff

**Source branch:** `tirth/final-dashboard`  
**Proposed review base:** `integration/nodezero-final`  
**Status:** Prepared for review; **do not merge without team approval**.

## Scope of independent contributions

1. **V7 Model Evaluation Lab** — `scripts/pages/3_V7_Model_Evaluation_Lab.py` presents the frozen 2023 historical V7 backtest, including strategy returns, equity paths, trade turnover, and methodological caveats. The V7 Top20 strategy returned approximately **−17.77%** compared with **SPY +25.35%** in the evaluated historical period. This does not demonstrate an investable advantage.
2. **Experiment 011 Model Comparison** — `scripts/pages/6_Experiment_011_Model_Comparison.py` displays the five-seed AAPL/MSFT historical binary-classification comparison from `demo_data/exp011_validation/`. Observed accuracy was **55.56% price-only** vs **58.10% price + news**, a **+2.54 percentage-point** difference. Repeated stock-date samples across seeds are not independent, and this does not establish statistical significance or future profitability. A news-source audit accompanies the data.
3. **Independent NCCL communication experiment** — `scripts/benchmark_nccl_collectives.py`, three `slurm/tirth_nccl_collectives*.sbatch` launchers, `scripts/summarize_nccl_collectives.py`, and `results/tirth_nccl/`. This is a **synthetic float32 all-reduce microbenchmark**; it is **not** V7 training, model inference, network bus-bandwidth measurement, or a financial experiment.
4. **NCCL Communication Benchmark dashboard** — `scripts/pages/7_NCCL_Communication_Benchmark.py` plots recorded collective latency by GPU count at a selected fixed message size. It presents the tracked measured 4-, 8-, and 16-GPU comparison; the 64-MiB selector and multi-GPU view were visually verified and the Streamlit test passed.

## Verified independent GPU measurements

The 4-GPU (62382779), 8-GPU (62383404), and 16-GPU (62383474) NERSC NCCL jobs **completed with exit code 0:0**. Their raw JSON files and nine-row `results/tirth_nccl/nccl_summary.csv` are tracked. See `results/tirth_nccl/README.md` for the full 4/8/16 comparison.

| Payload | Mean collective latency | Trial sample SD | Payload / elapsed time |
|---|---:|---:|---:|
| 1 MiB | 0.057900 ms | 0.001934 ms | 16.866 GiB/s |
| 16 MiB | 0.179687 ms | 0.000089 ms | 86.957 GiB/s |
| 64 MiB | 0.566866 ms | 0.021983 ms | 110.255 GiB/s |

The reported GiB/s uses one tensor payload divided by collective elapsed time, **not** NCCL interconnect bus bandwidth. The 4/8/16-GPU comparison includes one Slurm job per configuration with three short trials per size; across-job variance for those configurations remains unknown.

**Preliminary repeatability follow-up:** Slurm array tasks **62387375_1** and **62387375_3** were confirmed completed with exit code `0:0` (22 seconds each). Two output files identified job IDs **62387375** and **62387824**, each with 10 trials of 200 collectives. The supplied two-job summary measured 0.054489 / 0.179565 / 0.546907 ms at 1 / 16 / 64 MiB, with between-job sample SD 0.000706 / 0.000563 / 0.000586 ms. These scratch-only files and preliminary results are **not included in the tracked benchmark CSV**. Array task `_2` was last observed pending; no third-run result is claimed.

## Verification evidence

- On Perlmutter with `module load pytorch` (PyTorch **2.13.0+cu130**): `python -m pytest tests -q` reported **91 passed, 3 skipped in 12.58s**.
- In the separate Streamlit dashboard Python environment: `python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v` reported **1 passed**; it verifies initial render and changing the message-size selector from 64 to 16 MiB.
- CPU-only NCCL summary tests: `python -m unittest discover -s tests -p 'test_nccl_summary.py' -v` reported **3 passed**.
- `python -m compileall -q scripts tests nodezero_v6 nodezero_v7` completed without errors.
- The NCCL page was visually confirmed to display all tracked 4-, 8-, and 16-GPU results; its updated UI test passed.

The full PyTorch suite skips the optional Streamlit interaction test because that Python environment does not install Streamlit. These separate tests should continue to be run under their corresponding environments.

## Review and integration gates

1. The 4/8/16-GPU experiment results have been saved and documented. Repeatability is a preliminary, optional follow-up and is not a condition for this handoff.
2. Re-run the CPU, PyTorch, and Streamlit checks after this documentation update; the earlier recorded results are historical verification, not a fresh run.
3. Review the contributed files and reproducibility limits, then obtain explicit team agreement before merging the feature branch.
4. Keep teammates' branches, original NERSC working tree, private model checkpoints, credentials, and unrelated untracked files untouched.
5. Record actual NERSC job/accounting usage separately; the 4-GPU microbenchmark ran for approximately 22 seconds, not hours of GPU training.

## Additional exploratory training (not a completed result)

The branch also contains `scripts/tirth_exp011_gpu_ablation.py` and `slurm/tirth_exp011_ablation_4gpu.sbatch`. A **single-step CUDA smoke test** completed for price-only and price+news on the small 544-train/126-validation Experiment 011 dataset. Full multi-seed Slurm submissions were **rejected before allocation** with `QOSMaxWallDurationPerJobLimit` and later `Job request does not match any supported policy`. Therefore **there are no completed GPU ablation experiments, no validated ablation comparison, and no charged node-hours from those rejected submissions**. These files are explicitly exploratory and **not part of the demonstrated findings**; reviewers may exclude them from the integration if desired.

## Suggested review description

Add independent historical evaluation views, reproducible NCCL all-reduce timing and a Streamlit communication dashboard, with measured 4-, 8-, and 16-GPU evidence and automated tests. Two scratch-only repeatability outputs have preliminary analysis; a third run was not confirmed. The added Experiment 011 GPU training launcher is unrun and exploratory. This is a review handoff, **not** authorization to merge.
