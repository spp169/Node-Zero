# Tirth — Node Zero contribution handoff

**Source branch:** `tirth/final-dashboard`  
**Proposed review base:** `integration/nodezero-final`  
**Status:** Prepared for review; **do not merge without team approval**.

## Scope of independent contributions

1. **V7 Model Evaluation Lab** — `scripts/pages/3_V7_Model_Evaluation_Lab.py` presents the frozen 2023 historical V7 backtest, including strategy returns, equity paths, trade turnover, and methodological caveats. The V7 Top20 strategy returned approximately **−17.77%** compared with **SPY +25.35%** in the evaluated historical period. This does not demonstrate an investable advantage.
2. **Experiment 011 Model Comparison** — `scripts/pages/6_Experiment_011_Model_Comparison.py` displays the five-seed AAPL/MSFT historical binary-classification comparison from `demo_data/exp011_validation/`. Observed accuracy was **55.56% price-only** vs **58.10% price + news**, a **+2.54 percentage-point** difference. Repeated stock-date samples across seeds are not independent, and this does not establish statistical significance or future profitability. A news-source audit accompanies the data.
3. **Independent NCCL communication experiment** — `scripts/benchmark_nccl_collectives.py`, three `slurm/tirth_nccl_collectives*.sbatch` launchers, `scripts/summarize_nccl_collectives.py`, and `results/tirth_nccl/`. This is a **synthetic float32 all-reduce microbenchmark**; it is **not** V7 training, model inference, network bus-bandwidth measurement, or a financial experiment.
4. **NCCL Communication Benchmark dashboard** — `scripts/pages/7_NCCL_Communication_Benchmark.py` plots recorded collective latency by GPU count at a selected fixed message size. It deliberately does not infer 8-/16-GPU results before the data are available.

## Verified independent GPU measurements

The 4-GPU (62382779), 8-GPU (62383404), and 16-GPU (62383474) NERSC NCCL jobs **completed with exit code 0:0**. Their raw JSON files and nine-row `results/tirth_nccl/nccl_summary.csv` are tracked. See `results/tirth_nccl/README.md` for the full 4/8/16 comparison.

| Payload | Mean collective latency | Trial sample SD | Payload / elapsed time |
|---|---:|---:|---:|
| 1 MiB | 0.057900 ms | 0.001934 ms | 16.866 GiB/s |
| 16 MiB | 0.179687 ms | 0.000089 ms | 86.957 GiB/s |
| 64 MiB | 0.566866 ms | 0.021983 ms | 110.255 GiB/s |

The reported GiB/s uses one tensor payload divided by collective elapsed time, **not** NCCL interconnect bus bandwidth. Results cover one Slurm job with three short trials per size; between-job variance remains unknown.

**Repeatability follow-up:** three-task, 4-GPU array **62387375** was last observed partly pending. Inspect individual tasks and their output before claiming completion. The longer repeatability settings differ from the original three-job comparison.

## Verification evidence

- On Perlmutter with `module load pytorch` (PyTorch **2.13.0+cu130**): `python -m pytest tests -q` reported **91 passed, 3 skipped in 12.58s**.
- In the separate Streamlit dashboard Python environment: `python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v` reported **1 passed**; it verifies initial render and changing the message-size selector from 64 to 16 MiB.
- CPU-only NCCL summary tests: `python -m unittest discover -s tests -p 'test_nccl_summary.py' -v` reported **3 passed**.
- `python -m compileall -q scripts tests nodezero_v6 nodezero_v7` completed without errors.
- The NCCL page was visually confirmed to render the tracked 4-GPU result and disclose unavailable 8-/16-GPU data.

The full PyTorch suite skips the optional Streamlit interaction test because that Python environment does not install Streamlit. These separate tests should continue to be run under their corresponding environments.

## Review and integration gates

1. The 4/8/16-GPU experiment results have been saved and documented. When repeatability tasks finish, inspect their terminal states and JSON before adding between-job results.
2. Re-run the CPU, PyTorch, and Streamlit checks after any changes.
3. Review the contributed files and reproducibility limits, then obtain explicit team agreement before merging the feature branch.
4. Keep teammates' branches, original NERSC working tree, private model checkpoints, credentials, and unrelated untracked files untouched.
5. Record actual NERSC job/accounting usage separately; the 4-GPU microbenchmark ran for approximately 22 seconds, not hours of GPU training.

## Suggested review description

Add independent historical evaluation views, reproducible NCCL all-reduce timing and a Streamlit communication dashboard, with measured 4-, 8-, and 16-GPU evidence and automated tests. The separate repeatability follow-up has not yet been verified as complete. This is a review handoff, **not** authorization to merge.
