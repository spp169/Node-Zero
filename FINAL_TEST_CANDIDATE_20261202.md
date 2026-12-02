# Node Zero — Combined Final Test Candidate (December 2, 2026)

**Source snapshot:** `tirth/nodezero-combined-final` commit `3136515482315f796c6a42beff7012b0f599713f`, which contains Shiv's graph and GPU monitoring work, Tirth's new Streamlit pages, Experiment 011 historical CSVs, and published 4-/8-/16-GPU NCCL results.

**Research baseline:** `ved/final-handoff-20261201` commit `6b52887f8bc2caa8187327590e4a8a39166654f1`; its handoff and audit documents were copied here. Other existing research/results files were unchanged by this final-test branch unless listed below.

## Critical change: preserve the original frozen V7 implementation

The combined branch changed `nodezero_v7/model.py` so that zero-valued graph relationships generate exactly zero edges. That graph-aware behavior differs mathematically from the original frozen V7 model used for the six checkpoints and 2023 backtest.

This candidate:
1. Restores `nodezero_v7/model.py` to the original Ved handoff version, byte-for-byte, preserving the frozen checkpoint inference semantics.
2. Moves Shiv's new graph-forward behavior into `nodezero_v7/graph_model.py` as `NodeZeroV7Graph`. The optimizer and loss functions are copied unchanged. Model state-dict parameter names and layout remain the same.
3. Routes `scripts/train_v7_graph_ddp.py`, `scripts/evaluate_v7_graph_predictions.py`, and `scripts/smoke_integrated_graph_ddp.py` to `NodeZeroV7Graph`.
4. Routes the zero-graph-effect regression check to the graph-specific class; leaves the learning-rate optimizer test on the original class.

**Do not overwrite** `demo_data/v7_frozen_2023`, `v7_final_evaluation_freeze.json`, or any frozen checkpoints. Graph comparison results are separate **2022 validation experiments**, not updated 2023 test results.

## What is already verified from GitHub

- Tirth's three NCCL JSON artifacts: Slurm jobs `62382779` (4 GPUs), `62383404` (8 GPUs), `62383474` (16 GPUs). All three are recorded `COMPLETED 0:0` in Ved's Slurm query.
- `results/tirth_nccl/nccl_summary.csv` contains 9 rows, matching the JSON mean latency values to CSV precision; includes 1/16/64 MiB measurements at 4/8/16 GPUs.
- Experiment 011 historical output: 630 saved seeded prediction rows. Price-only 350/630 = 55.56%; price+news 366/630 = 58.10%; exploratory 2.54 pp improvement (not full V7, not 630 independent dates).
- Frozen Top20 2023 result: -17.77% versus SPY +25.35%.
- Ved's five paired 2022 validation LR results and 90-epoch comparison are already documented and CSVs tracked.
- The graph smoke job `62389277` and five 16-GPU ablation jobs `62389868`, `62389869`, `62389871`, `62389874`, `62389875` were reported `COMPLETED 0:0`; 12/12 epochs confirmed for both seed-7 and seed-17 pairs.
- Three more ablation jobs `62419262`, `62419264`, and `62419265` were still PENDING in Ved's last visible Slurm report. Check those before claiming a four-seed conclusion.

## Tests to execute on a fresh Perlmutter checkout

```bash
module load pytorch
cd "$SCRATCH/Node-Zero"
git fetch origin release/final-test-20261202

# Use a fresh independent worktree; do not modify your existing one.
REVIEW="$SCRATCH/Node-Zero-final-test-20261202"
git worktree add --detach "$REVIEW" origin/release/final-test-20261202
cd "$REVIEW"

python -m compileall -q scripts tests nodezero_v6 nodezero_v7
python -m pytest tests -q
```

If the checkout already exists, use `git -C "$REVIEW" status --short` and `git -C "$REVIEW" rev-parse HEAD` to inspect it first; do not try to overwrite a dirty worktree. Use SSH keepalives or `tmux` if disconnected.

### Optional important regression check

Verify frozen version string/content against Ved's branch:
```bash
git show origin/ved/final-handoff-20261201:nodezero_v7/model.py | sha256sum
sha256sum nodezero_v7/model.py
```
The hashes must match after the restore.

## Portable Streamlit verification (local Mac or preinstalled Streamlit environment)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python scripts/check_demo.py
python -m unittest discover -s tests -p 'test_tirth_dashboard_pages.py' -v
python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v
python -m streamlit run scripts/Node_Zero.py
```
Manually open the three new pages and check historical-date labels, navigation, and charts. Obtain true screenshots and a backup recording. Passing tests does not imply a live website was hosted.

## Remaining release gates

- [ ] Confirm full Perlmutter unit/regression test results on this precise branch.
- [ ] Confirm optional demo Streamlit environment tests on this precise branch.
- [ ] Check all eight graph jobs, their 12-epoch validation metrics, matched-seed differences, and GPU statuses. Publish only reviewed small CSVs; never merge private scratch `runs/` into Git.
- [ ] Publish the verified full 12-job final LR metrics CSV `results/v7_scaling/final_lr_all_verified_20261201.csv` from Ved's isolated Perlmutter worktree if it is not yet committed.
- [ ] Review the graph model isolation and confirm compatibility with stored experimental checkpoints.
- [ ] Inspect and fix dated/obsolete text in the old README and teammate reports; don't imply pending jobs are pending when completion has been verified.
- [ ] Team review/approval; keep all PRs open until final tests and the presentation pass.
