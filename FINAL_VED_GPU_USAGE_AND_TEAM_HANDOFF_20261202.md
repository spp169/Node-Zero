# Node Zero — Ved's compute allocation and final teammate handoff
**Prepared December 2, 2026 · project reporting draft**

## GPU accounting — distinguish all units

**Allocation-balance method, user reported:**
- Opening allocation: **100 hours**.
- After earlier coursework: approximately **88 hours remaining**.
- Latest remaining balance reported: **36.5 hours**.
- **Estimated Node Zero allocation consumption: ~51.5 allocation hours**, computed as 88 − 36.5, conditional on other usage between readings being exclusively Node Zero and both balances being in the same charged unit.
- Coursework used approximately 12 of the initial 100 allocation hours. Total account consumption from original balance is 63.5 hours; **do not describe 63.5 as Node Zero-only**.

**Slurm/job-name method, earlier audit from user's per-job accounting report:** ~**167.08 GPU-hours** across **115 identifiable Node Zero jobs** during October–December 1. A separately reported approximate **42.15 GPU-node-hours** used per-job node allocation information (vs 41.77 from dividing all GPU-hours by four). This is a **job-name-filtered lower bound** and may omit ambiguous interactive allocations or jobs outside the date window. Since the original raw Slurm report is not embedded in this document, **reproduce and reconcile before treating it as independently audited**.

**Never equate:** GPU-hours, 4-GPU-node hours, NERSC charged allocation hours, and wall-clock runtime. NERSC usage may reflect charging policies. Display **~51.5 allocation hours (balance-based estimate)** as the primary slide figure only when describing the user's account-balance calculation and giving its assumption. For an auditable job-only claim, use the job-level table, not an assumed conversion.

**New verified jobs, not necessarily included in the older 115-job audit:**
- 4-GPU graph integration `62389277`: COMPLETED 0:0, 32 sec.
- 16-GPU graph/no-graph pairs: seed 7 (`62389868`, `62389869`), 17 (`62389871`, `62389874`), 42 (`62389875`, `62419262`), 123 (`62419264`, `62419265`): all reported COMPLETED 0:0.
- Final extra exploratory 16-GPU seed pairs 101 (`62450850`, `62450851`) and 2026 (`62450852`, `62450853`) were PENDING in latest user-supplied `sacct` output. They may change remaining allocation balance; **check their actual state before finalizing totals**.
- Tirth NCCL jobs `62382779` 4 GPU, `62383404` 8 GPU, `62383474` 16 GPU: reported COMPLETED 0:0, but do not attribute these to Ved's individual contribution without confirmation of account allocation/ownership.

## Ved's technical contributions

1. Built and ran the final V7 Large 12-layer/768-hidden distributed multimodal training on 16 Perlmutter A100 GPUs, tested scaling from 4 to 16 GPUs, ran multi-seed variants, learning-rate studies and profiling.
2. Investigated price vs FinBERT-news input and ranking/portfolio objectives; ran the paired equal/separate news LR experiments: five-seed mean 2022 validation IC 0.038848 vs 0.037588, separate won 2/5 seeds. 90-epoch seed-42 extension did not improve the observed best IC.
3. Trained/froze six historical V7 checkpoints and evaluated the untouched 2023 hold-out once: Top-20 -17.77%, SPY +25.35%, not a successful strategy and not live trading.
4. Implemented the main portable Streamlit demo and bundled frozen 2023 equity/trade/rank CSVs. Added research-scenario features and local AI integration as optional tools.
5. Integrated teammates' graph work, evaluation pages, and NCCL evidence into `release/final-test-20261202`. Separated Shiv's experimental graph model in `nodezero_v7/graph_model.py` from the original frozen V7 model, and fixed four Streamlit chart/table compatibility errors.

## Teammate contributions in final release

- **Shiv:** Point-in-time financial relationship graph construction, graph-enabled vs disabled training scripts, GPU monitoring/mapping and distributed smoke tests; paired graph ablations are **experimental 2022 validation** and must not be confused with frozen V7 hold-out results.
- **Tirth:** Experiment 011 AAPL/MSFT five-seed historical model comparison: 55.56% price-only vs 58.10% price+news (+2.54 percentage points; same observations repeat across seeds); new website pages for V7 evaluation, Experiment 011 and NCCL. Synthetic NCCL all-reduce 4/8/16-GPU 64 MiB latency: 0.566866/1.703542/1.842251 ms respectively. One measurement/job at each GPU scale; not full-model training speedup.

## Remaining last-night steps

1. Run `python -m pytest tests -q` on the **exact** `release/final-test-20261202` commit and keep command output; targeted 19 tests passed on a prior release checkout, not proof of the full suite.
2. Run `python scripts/check_demo.py`, `test_tirth_dashboard_pages.py`, `test_nccl_dashboard.py`, open all website pages and capture real screenshots after Streamlit compatibility fixes.
3. Verify the remaining four Slurm jobs' completion and compare all available graph/no-graph seed pairs; do not claim a positive graph effect before this summary.
4. Optionally publish the small verified `results/v7_scaling/final_lr_all_verified_20261201.csv` from Perlmutter and reviewed graph IC comparison; no raw `runs/` archives or personal data.
5. Merge draft PR [#6](https://github.com/spp169/Node-Zero/pull/6) into Ved's handoff branch, then [#5](https://github.com/spp169/Node-Zero/pull/5) into the feature branch, then [#3](https://github.com/spp169/Node-Zero/pull/3) into `main` **only after final tests and required team approvals**. Do not re-merge Shiv's old PR #4 because the combined release already incorporates its graph changes.
6. Final slides and real website recording. No further GPU training is necessary unless a tested result reveals a genuine gap.

**All compute figures above include their method and uncertainty; do not call the allocation-balance estimate a verified Slurm sum.**
