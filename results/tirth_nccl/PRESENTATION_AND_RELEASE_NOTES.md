# Tirth — Node Zero final presentation notes and evidence checklist

**Review branch:** `tirth/final-dashboard`  
**Audience:** course evaluators and teammates. The material below is historical research and engineering evaluation, **not investment advice**.

## Suggested 3-minute personal contribution walkthrough

**0:00–0:40 — V7 Model Evaluation Lab.** Show the Streamlit page `3_V7_Model_Evaluation_Lab.py`. It uses the team's frozen historical 2023 V7 outputs and explicitly displays an unsuccessful Top20 strategy: approximately **−17.77% total return versus SPY +25.35%**. Explain why the saved 2023 evaluation is not a live trading signal.

**0:40–1:15 — Experiment 011 Model Comparison.** Show `6_Experiment_011_Model_Comparison.py` and its saved prediction records. In the historical AAPL/MSFT five-seed test, price-only classification accuracy was **55.56%**, compared with **58.10%** for price + news (**+2.54 percentage points**). Emphasize that the same dates repeat across seeds, so these are not 630 independent market events; the result does not prove statistical significance, future returns, or profitability. Point to the accompanying news-source audit.

**1:15–2:10 — Independent NCCL communication experiment.** Show `7_NCCL_Communication_Benchmark.py` and the tracked raw JSON. One successful NERSC job (62382779) measured 4-GPU synthetic float32 NCCL SUM all-reduce latency for 1, 16, and 64 MiB payloads: **0.057900, 0.179687, and 0.566866 ms**, respectively. These are *slowest-rank collective timings*, not V7 training speedup, trained-checkpoint inference, or physical interconnect bandwidth. The 8-GPU job (62383404) and 16-GPU job (62383474) completed with exit code 0:0. At 64 MiB, their measured slowest-rank mean collective latencies were **1.703542 ms** and **1.842251 ms** respectively, versus **0.566866 ms** at 4 GPUs. Single-job measurements and different node layouts do not establish causal effects. Two repeatability tasks completed successfully; their preliminary two-job statistics are documented separately in the NCCL README. The third task is unverified, and those scratch-only results are not part of the tracked 4/8/16-GPU comparison.

**2:10–3:00 — Verification, limitations, reproducibility.** Show the independent branch's added benchmark tools and automated tests. On Perlmutter's PyTorch environment the team-wide test command reported **91 passed, 3 skipped**; the NCCL Streamlit interaction test passed separately in the Streamlit environment. Point out that one 4-GPU benchmark's recorded elapsed allocation was **22 seconds on one node**, or ~**0.0061 elapsed node-hours before charging rules**. The user's reported overall allocation usage of **~6 of 50 hours** has not been reconciled with Slurm's individual-job evidence and must not be presented as the sum of these personal jobs.

## Before marking this complete

- [x] Historical V7 evaluation view published and browser checked
- [x] Experiment 011 comparison view published
- [x] Four-GPU NCCL raw data, CSV, source, and limitations published
- [x] NCCL dashboard browser checked and automated interaction verified
- [x] Full PyTorch test suite reported 91 passed, 3 skipped
- [x] Both V7 and Experiment 011 Streamlit interaction tests passed (2/2)
- [x] Validated 8-/16-GPU completed jobs and published their JSON plus 9-row CSV
- [x] Document two completed repeatability tasks and preliminary two-job variation, without claiming a completed three-job study
- [ ] Re-run all regression suites after final result updates
- [ ] Verify actual charged usage from the allocation reporting source if required for course reporting; do not substitute elapsed node-hours
- [ ] Request team review of the independent feature branch, then merge only with team approval
- [ ] Confirm course deliverables, due date, and presentation format directly against the syllabus

## Incomplete exploratory work is outside the demonstrated findings

The independent Experiment 011 GPU ablation script passed a one-step CUDA smoke test, but **the full four-GPU multi-seed job was never accepted by Slurm**. Do not claim completed ablation training, improved validation accuracy, or allocated GPU-hours from those rejected submissions. The previously published five-seed Experiment 011 dashboard is a separate historical analysis.

The three-task NCCL repeatability array is incompletely verified. Its third task is not required to review or present the completed 4/8/16-GPU comparison. No additional GPU jobs or support requests are required for this handoff.

## Reproduction and review pointers

- Main demo: `python -m streamlit run scripts/Node_Zero.py` from the repository root in the Streamlit environment
- NCCL tests, in a suitable Python environment: `python -m unittest discover -s tests -p 'test_nccl_summary.py' -v` and `python -m unittest discover -s tests -p 'test_nccl_repeatability.py' -v`
- NCCL Streamlit test: `python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v`
- Added historical dashboard tests: `python -m unittest discover -s tests -p 'test_tirth_dashboard_pages.py' -v`
- Full PyTorch test suite: `module load pytorch; python -m pytest tests -q` (optional Streamlit tests skip in an environment without Streamlit)
- Team review comparison: https://github.com/spp169/Node-Zero/compare/integration/nodezero-final...tirth/final-dashboard

All work is kept on `tirth/final-dashboard`; this note is not permission to merge or to overwrite teammates' branches.
