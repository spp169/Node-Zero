# Node Zero — December 1 Final Experiment and Git Handoff

## December 1 release-test audit

Perlmutter's numerical test run produced **51 passed, 1 failed** before the test-only precision fix. The failing test was `test_price_and_news_learning_rates_differ`, whose exact floating-point ratio assertion compared `0.0003 == 3 * 0.0001`. The optimizer parameter-group assertions passed. The comparison has now been changed in the review branch to `pytest.approx(..., rel=1e-12)`; **a fresh test run is still required**.

The separate Streamlit AppTest smoke suite reported **PASS: all portable-demo smoke checks** across the landing page, frozen portfolio replay, stock universe, headline abstention, IPO scenario calculations, historical assistant and offline current-market page. Streamlit emitted a deprecated `use_container_width` notice and bare-mode `ScriptRunContext` warnings; those were not smoke-test failures.

Perlmutter's `git status --short` also revealed unrelated untracked backups, logs, unexpected quote-named files and historical scripts. Do not use `git add .`; inspect those names and curate only intended source files and small result CSVs for any push.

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

**Scope:** This is the handoff for the final V7 distributed-training experiments on NERSC Perlmutter and the associated GitHub release workflow. Status here is based on the reported Slurm output of December 1, 2026. It is not a claim that pending jobs have produced metrics.

## Verified job status, December 1

**Completed profiling jobs**
- 4-GPU utilization profile: `62340204`, `COMPLETED`, 00:07:15.
- 16-GPU short profile: `62340282`, `COMPLETED`, 00:01:07.
- The profiling scripts are `slurm/v7_gpu_util_profile_4gpu.sbatch` and `slurm/v7_profile_16gpu.sbatch`. Their specific utilization, communication, or memory *numbers* must be extracted from output before reporting them. Job completion alone is not a measurement.

**Earlier completed 30-epoch, 16-GPU LR ablation**
- Separate, seed 42: `62337305`; equal, seed 42: `62337307`.
- Separate, seed 123: `62337308`; equal, seed 123: `62337319`.

**Submitted and PENDING (Priority) when last checked**
| ID | News learning rate | Seed | Epochs |
|---|---|---:|---:|
| 62340567 | equal (0.0003) | 7 | 30 |
| 62340568 | separate (0.0001) | 7 | 30 |
| 62340569 | equal (0.0003) | 17 | 30 |
| 62340570 | separate (0.0001) | 17 | 30 |
| 62340571 | equal (0.0003) | 101 | 30 |
| 62340573 | separate (0.0001) | 101 | 30 |
| 62340574 | equal (0.0003) | 42 | 90 |
| 62340575 | separate (0.0001) | 42 | 90 |

Each new training job requests **4 Perlmutter A100 nodes, 16 GPUs, full epochs with no step cap**. This is a total of eight distinct submissions, *not* 128 simultaneously allocated GPUs. The 30-epoch experiments extend the existing 42/123 seed comparison to five paired seeds. The 90-epoch pair tests the training-duration sensitivity at seed 42. Any benefit is unproven until logs are verified.

## First: collect completion and measurements

On **Perlmutter**, use your own NERSC account (not a login shared with teammates):

```bash
cd "$SCRATCH/Node-Zero"
module load pytorch
squeue -u "$USER" -o "%.12i %.30j %.2t %.10M %.4D %R"
sacct -X -j 62340204,62340282,62340567,62340568,62340569,62340570,62340571,62340573,62340574,62340575 \
  --format=JobID,JobName%35,State,Elapsed,ExitCode
iris
```

Confirm every training job is `COMPLETED` with exit code `0:0`. Examine the job-specific `logs/` files and each `runs/<experiment>_<jobid>/metrics.jsonl`. The `runs/` directories are generated **when jobs start**; they are ignored by Git.

From a checkout containing the proposed new final summarizer:

```bash
python scripts/summarize_v7_final_20261201.py
```

The summarizer strictly checks every epoch, world size (16), unlimited full-epoch steps, both learning rates, news enabled, numeric validation IC, and actual training timings. It reads *only* training/2022-validation JSONL logs for the 12 listed job IDs. It creates small CSVs in `results/v7_scaling/` **only from validated completed logs**:

- `final_lr_all_verified_20261201.csv` — verified individual runs.
- `final_lr_pairs_30epoch_20261201.csv` — paired 30-epoch validation IC, up to five seeds.
- `final_lr_pairs_90epoch_20261201.csv` — one controlled 90-epoch pair.

If some experiments have not finished, the output is **partial**, not the final five-seed conclusion. Do not publish a 90-epoch claim unless both long jobs have completed. The preexisting `scripts/summarize_v7_lr_16gpu.py` covers only seeds 42 and 123 at 30 epochs; **it does not summarize these eight new jobs**.

The 4-GPU utilization monitor writes `logs/v7_gpu_util_62340204.csv`, and the 16-GPU profile writes its artifacts to `runs/v7_profile_16gpu_62340282/`. Review those files before quoting new GPU utilization or bottleneck figures. No inference or profiling results should be invented.

## What Node Zero actually demonstrates

1. **Implemented:** A multimodal historical forecasting pipeline with 120-day stock-feature windows, frozen FinBERT news embeddings, Transformer-based rank/return modeling, gated fusion, and DDP training on 4/8/16 GPUs.
2. **Measured:** Scaling/throughput, GPU memory, repeatability, and a 2022 validation ranking metric. The new jobs specifically study LR choice and training duration.
3. **Frozen financial test:** The already completed 2023 V7 ensemble historical Top-20 backtest yielded **−17.77%**, versus **SPY +25.35%**. This result remains unchanged; further experiments must **not** select a new strategy or checkpoint using the held-out 2023 period.
4. **Demo boundaries:** Streamlit provides historical results and research/scenario tools. Saved market snapshots are not live prices; manually entered IPO valuation assumptions are not trained IPO forecasts; local Gemma explanations are not verified investment advice; the company-relation feature is currently a placeholder.

See [DEMO_README.md](DEMO_README.md), [FINAL_RELEASE_CHECKLIST.md](FINAL_RELEASE_CHECKLIST.md), and [PROJECT_FEEDBACK_STATUS.md](PROJECT_FEEDBACK_STATUS.md) for more details.

## GitHub publication procedure

**Git repository:** `spp169/Node-Zero`. The validated research branch is `ved/price-rag-16gpu`; team review is required before a merge to `main`. Do not use `git add .`, `git push --force`, or commit raw news, checkpoints, private data, or unreviewed logs.

After experiments complete, on a trusted checkout:

```bash
git status --short
git branch --show-current
git remote -v
# Do not pull/rebase while you have uncommitted local edits.
# Stage only deliberate source files and small audited outputs:
git add scripts/submit_nodezero_final_v7.py
git add slurm/v7_lr_{equal,separate}_seed{7,17,101}_e30.sbatch
git add slurm/v7_lr_{equal,separate}_seed42_e90.sbatch
# Add only after the summarizer has produced and you reviewed them:
git add results/v7_scaling/final_lr_*_20261201.csv
git diff --cached --stat
git diff --cached --check
git status --short
git commit -m "Record final V7 paired LR training jobs and audited summaries"
git push origin ved/price-rag-16gpu
```

The `git add` for summary CSVs is optional until metrics actually exist. If the repo has modified local files or the GitHub SSH connection fails, **do not force-push or overwrite anything**: preserve the local changes, inspect `git status` and `git remote -v`, and use your authorized Mac checkout or troubleshoot the SSH connection. Our previously observed Perlmutter-to-GitHub SSH connection disconnected during `git pull`; the Slurm training itself does not depend on that pull.

Generated training outputs remain on Perlmutter and are **not uploaded automatically**. For a small release snapshot, commit CSV summaries and the verified scripts; archive large checkpoints separately according to NERSC data-retention rules. Do not redistribute third-party headline datasets.

### Team continuation after individual GPU allocation

Teammates should use **their own NERSC identities**, verify remaining allocation with `iris`, and avoid resubmitting identical runs. Remaining hours reported informally by another team member are not a verified quota. Assign genuinely unanswered questions: more paired random seeds if the five-seed LR result is inconclusive; profiler-driven bottleneck analysis if a trace exposes a credible optimization; or a carefully controlled fixed-batch repeat. Use independent output paths and Slurm IDs, log the exact Git revision, and validate metrics before adding them to the final report.

## Final presentation evidence gate

Before final submission:
- [ ] All 8 new training jobs have terminal Slurm states; errors and retries documented.
- [ ] All final LR CSV rows verified from complete logs and inspected for outliers.
- [ ] Profiling output examined and GPU-utilization claim scoped to the number of GPUs actually monitored.
- [ ] README and charts contain no speculative final values.
- [ ] Frozen 2023 results preserved and clearly distinguished from 2022 validation.
- [ ] Perlmutter tests pass: `python -m pytest tests -q`.
- [ ] Demo smoke test passes in the Streamlit environment: `python scripts/check_demo.py`.
- [ ] Team approves integration and final slide/report claims.

**Research conclusion to preserve:** Node Zero successfully implemented and benchmarked distributed multimodal training, but the frozen 2023 trading result did not demonstrate out-of-sample profitability.
