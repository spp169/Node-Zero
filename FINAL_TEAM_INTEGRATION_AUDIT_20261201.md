# December 1 Final Integration Audit — Node Zero

**Status: review in progress — do not treat this file as a deployment or test certificate.**

## Repository state checked from GitHub

- `main` remains at `a2b50bc7ec766f1edc17137171a2abde455e16b4`, behind the final V7 website and experiments.
- `ved/final-handoff-20261201`: `18ad617d011ba8462b4df5b155ed7ae469bd195c`.
- `integration/nodezero-final`: `4306d68d3834fecd1c54123d3905bafa9dcf1f76`, contains Shiv's graph/monitoring changes, but has diverged from Ved's latest handoff branch.
- `shiv/final-development`: `fdac802cc5bb7532dfd4825c0d3ee476cc295e85`. PR #4 into `ved/price-rag-16gpu` is still open and GitHub reports `mergeable=false`.
- `tirth/final-dashboard`: `a7152d24091364265f14f05b10f2a3ae43a472ee`, **21 commits ahead of `integration/nodezero-final`** (no commits behind). Has three new Streamlit pages, Experiment 011 historical data artifacts, and NCCL benchmarking code/results. No PR was observed for this branch.
- PR #5 is a draft into `ved/price-rag-16gpu`, still open. PR #3 into `main` is still open. **None of these branches are confirmed merged into `main`.**

## Code/data audit

- **V7 demo:** The pre-existing `scripts/check_demo.py` smoke checks passed in Ved's Perlmutter Streamlit environment earlier December 1. This is **not** proof the three new Tirth pages work in the *combined* application. Those pages are not yet in the integration branch.
- **Shiv graph and monitoring:** Tests/scripts exist, including point-in-time date-aware graph filtering, rank GPU monitoring, 4-GPU integration smoke and planned 16-GPU graph ablations. The graph Slurm launchers hard-code Shiv-specific checkout locations or dataset paths. Before any GPU job, confirm directory/data access, partition/QoS, task bindings, and that graph training cannot silently change the frozen 2023 baseline. Treat graph research as experimental until validated; do not claim benefits without comparative evidence.
- **Tirth V7 Model Evaluation Lab:** Reads the frozen `demo_data/v7_frozen_2023/ensemble_top20` data. Use historical-only labels; do not confuse its Top20 portfolio with 2022 validation.
- **Tirth Experiment 011:** Independently recomputed CSV values from 630 saved rows: price-only 350/630 = **55.56%**, price+news 366/630 = **58.10%**; difference **+2.54 percentage points**. Five seeds share repeated stock-date observations; not 630 independent market events and not the final V7 portfolio evaluation.
- **Tirth NCCL:** Tracked 4-GPU/one-node result job `62382779` has synthetic float32 all-reduce means **0.057900 ms (1 MiB), 0.179687 ms (16 MiB), 0.566866 ms (64 MiB)**. Three trials in one job; the payload/time figure is **not** bus bandwidth. Two multi-node jobs `62383404` (8 GPUs) and `62383474` (16 GPUs) were **PENDING at the last documented status**; their current Slurm states and any JSON outputs have not been checked in this chat. Do not submit duplicates.
- **Existing final LR:** 12/12 V7 LR metrics validated; five seed mean 2022 validation IC equal **0.038848**, separate **0.037588** (difference **−0.001261**); 90 epochs did not improve the seed-42 best validation IC. Frozen 2023 test is unchanged: Top20 **−17.77%** versus SPY **+25.35%**.

## Critical frozen-V7 model-compatibility gate

**The integrated graph branch changes the shared model forward behavior.** In the original Ved V7 model, `relation_score(zeros)` is a learned linear layer (with bias) and its off-diagonal output can contribute to the neighbor pathway even with an all-zero input tensor. Shiv's modified `nodezero_v7/model.py` multiplies `relation_score(relation)` by a nonzero-edge mask, forcing an exactly zero adjacency for missing/zero relationships. This is arguably a more appropriate graph representation, but **it changes inference mathematics for the previously frozen six V7 checkpoints** unless the learned graph biases/neighbor branch happen to be exactly irrelevant.

Therefore:
1. Preserve the original model implementation as the version of record for frozen 2023 predictions, checkpoint hashes, and `demo_data/v7_frozen_2023`.
2. Run an explicit before/after checkpoint prediction-equivalence test on saved 2022 or 2023 example inputs (no retraining) if the team wants to claim compatibility. Do not assume it.
3. Prefer isolating Shiv's graph-aware model variant in a separate class or module, and keep its graph experiments clearly labeled as **new, separately trained**, not the frozen final V7 run.
4. Do **not** regenerate or overwrite the published frozen 2023 results with the changed forward code. This is a release/merge gate, not a recommendation to tune on the test year.

## Minimal final check on Perlmutter (owner/authorized collaborator)

```bash
# No training; check Tirth's two queued multi-node jobs first.
sacct -X -j 62382779,62383404,62383474 \
  --format=JobID,JobName%28,State,Elapsed,ExitCode,AllocTRES%50
squeue -u "$USER"

# Quick source check on a fresh, clean review checkout with Tirth's work:
module load pytorch
python -m compileall -q scripts tests nodezero_v6 nodezero_v7
python -m pytest tests/test_nccl_summary.py tests/test_nccl_repeatability.py \
  tests/test_financial_graph.py tests/test_pit_financial_graph.py \
  tests/test_v7_feedback_requirements.py -q

# In Streamlit demo environment, after checking out tirth/final-dashboard:
python scripts/check_demo.py
python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v
```

**Manual new page checks (all three):** `scripts/pages/3_V7_Model_Evaluation_Lab.py`, `scripts/pages/6_Experiment_011_Model_Comparison.py`, `scripts/pages/7_NCCL_Communication_Benchmark.py`. Existing `scripts/check_demo.py` does **not** include these pages in its main smoke-page list; verify them explicitly using Streamlit AppTest or browser interactions. Take genuine screenshots, not rendered mockups.

## Decision on remaining GPU hours

**Do not run training just to spend an allocation.** New GPU work is worth doing only if it closes a presentation-critical evidence gap and can finish, validate and be published before submission. First check the pre-existing 8-/16-GPU NCCL jobs listed above; if complete, publish their verified JSON and regenerate the NCCL summary. If they failed, diagnose before deciding whether a repeat is scientifically useful. A 4-GPU graph smoke test can establish whether the experimental graph model executes; it **does not** establish improvements in prediction quality or justify a claim that the graph is part of the frozen 2023 results. Avoid new 16-GPU graph ablations without a clear controlled comparison, approved budget and time to examine outcomes.

## Handoff tomorrow: finish, validate, record

1. Resolve integration branch ownership; merge/rebase review safely using PRs. Do not force push anyone's work, delete branches, or assume branch changes are in main.
2. Confirm repository code actually launches locally. Use `python -m streamlit run scripts/Node_Zero.py` from a clean checkout with all team additions, plus individual page checks; screenshot the real historical equity curve and GPU charts.
3. Review Tirth's Exp011 comparison and NCCL pages, Shiv's graph code, and all publication-date claims in final slides. State clearly which findings were validated and which were exploratory.
4. Ensure result CSVs and Slurm scripts in Ved's separate Perlmutter worktree are staged/pushed **curated only**, rather than `git add .`.
5. Run full tests in the final *combined* branch if time allows. A prior passing test on a separate branch is not a combined-release verification.
6. Record the live demo, capture a screen recording as offline fallback, rehearse timings, integrate genuine screenshots into the editable slides, and obtain team approval before merging/submitting.

**No remote Perlmutter jobs were submitted by this audit. No remote live website runtime or GitHub deployment was claimed.**
