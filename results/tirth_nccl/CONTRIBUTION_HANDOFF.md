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

The 4-GPU, one-node NERSC Slurm job **62382779** completed successfully. The tracked JSON and CSV are `results/tirth_nccl/nccl_4gpu_62382779.json` and `results/tirth_nccl/nccl_summary.csv`.

| Payload | Mean collective latency | Trial sample SD | Payload / elapsed time |
|---|---:|---:|---:|
| 1 MiB | 0.057900 ms | 0.001934 ms | 16.866 GiB/s |
| 16 MiB | 0.179687 ms | 0.000089 ms | 86.957 GiB/s |
| 64 MiB | 0.566866 ms | 0.021983 ms | 110.255 GiB/s |

The reported GiB/s uses one tensor payload divided by collective elapsed time, **not** NCCL interconnect bus bandwidth. Results cover one Slurm job with three short trials per size; between-job variance remains unknown.

**Pending at last observed status:** 8-GPU/two-node job **62383404** and 16-GPU/four-node job **62383474** were `PENDING` with no nodes assigned and no verified output JSON. Do not report results, rerun duplicates, or count their node-hours until the jobs actually execute.

## Verification evidence

- On Perlmutter with `module load pytorch` (PyTorch **2.13.0+cu130**): `python -m pytest tests -q` reported **87 passed, 1 skipped in 9.93s**.
- In the separate Streamlit dashboard Python environment: `python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v` reported **1 passed**; it verifies initial render and changing the message-size selector from 64 to 16 MiB.
- CPU-only NCCL summary tests: `python -m unittest discover -s tests -p 'test_nccl_summary.py' -v` reported **3 passed**.
- `python -m compileall -q scripts tests nodezero_v6 nodezero_v7` completed without errors.
- The NCCL page was visually confirmed to render the tracked 4-GPU result and disclose unavailable 8-/16-GPU data.

The full PyTorch suite skips the optional Streamlit interaction test because that Python environment does not install Streamlit. These separate tests should continue to be run under their corresponding environments.

## Review and integration gates

1. When the two queued jobs reach terminal states, inspect Slurm exit codes and saved JSON; add only validated measurements, regenerate the combined CSV, and update the research report.
2. Re-run the CPU, PyTorch, and Streamlit checks after any changes.
3. Review the contributed files and reproducibility limits, then obtain explicit team agreement before merging the feature branch.
4. Keep teammates' branches, original NERSC working tree, private model checkpoints, credentials, and unrelated untracked files untouched.
5. Record actual NERSC job/accounting usage separately; the 4-GPU microbenchmark ran for approximately 22 seconds, not hours of GPU training.

## Suggested review description

Add independent historical evaluation views, reproducible NCCL all-reduce timing and a Streamlit communication dashboard, with measured 4-GPU evidence and automated tests. The 8- and 16-GPU NCCL follow-up jobs are still pending; no multi-node results are claimed. This is a review handoff, **not** authorization to merge.
