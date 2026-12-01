# FINAL TEAM HANDOFF — SHIV AND TIRTH
**Node Zero · December 1, 2026**

> **Read this before changing code.** The base branch is `ved/final-handoff-20261201`, not `main`. Draft PR #5 targets `ved/price-rag-16gpu`; the default `main` branch is older and does not yet contain the final demo. This file is an actionable handoff; do not mistake queued/completed Slurm jobs for a source-code merge.

## Team responsibilities and deliverables

### Shiv — website lead and presentation screenshots
1. Take ownership of the portable **Streamlit demo**. Verify installation, inspect each page, and improve visual consistency, responsive layout and readability.
2. **Run the real dashboard** and capture genuinely rendered screenshots of (a) V7 historical 2023 Top-20 return cards and the full strategy vs SPY chart; (b) the historical stock ranking for a selected 2023 date; (c) measured training and inference GPU scaling; and (d) paired five-seed LR results. No mocked or AI-generated screenshots presented as actual app output.
3. Check the exact historical data source `demo_data/v7_frozen_2023/`. Do **not** substitute unrelated V6 files or re-run 2023 evaluation.
4. Keep data-source dates and limitations visible. Fix the Streamlit `use_container_width` deprecation warnings where practical, while preserving app behavior.
5. Deliver a separate pull request, screenshots, and an offline live-demo runbook. Create a short screen recording as a fallback if practical.

### Tirth — scientific verification, report and slide lead
1. Verify the final quantitative claims against `results/v7_scaling/`, the two final LR paired CSVs, `DEMO_README.md`, `v7_final_evaluation_freeze.json`, and `FINAL_PROJECT_REPORT_DRAFT.md`.
2. Integrate the accurate final five-seed learning-rate outcomes into the final report and presentation. Produce readable method, dataset-split, architecture, DDP/NCCL scaling, ablation, 2023 backtest, limitations and lessons-learned slides. Use actual website screenshots from Shiv.
3. Verify that 2022 validation and frozen 2023 held-out claims are never mixed. Preserve the frozen 2023 result and frozen-checkpoint hashes. Do not re-select models using the 2023 outcome.
4. Confirm citations and course-specific submission requirements with the team. Review Shiv's PR for accurate metric wording and visible limitations.
5. Deliver a separate PR for docs/slides, and prepare an evidence-backed presenter script with an offline demo fallback.

### Ved — final result release and integration owner
1. Finish curated Git commit of `results/v7_scaling/final_lr_all_verified_20261201.csv`, eight new Slurm scripts, and `scripts/submit_nodezero_final_v7.py` from the separate Perlmutter worktree. Never add private raw runs or `logs/` wholesale.
2. Confirm updated code/tests in the release worktree. Earlier baseline: 51 numerical tests passed, one exact-floating-point comparison failed; the test-only fix was committed in the review branch but a targeted rerun was not yet observed. Streamlit demo smoke checks passed.
3. Review both teammates' PRs, coordinate integration with repository owner, and submit final artifacts. PR #5 is currently a **draft** and must not be presented as already merged into `main`.

## Access and permissions

**GitHub:** `spp169/Node-Zero` is a **private** repository. Access is per GitHub account. The connected contributor has push access but **not admin/maintain rights**, so cannot issue collaborator invitations. Repository owner/admin `spp169` must open **Settings → Collaborators and teams / Collaborators → Add people**, enter each teammate's exact GitHub username and grant repository **Write** access if it is not already available. Existing write access is sufficient; do not create invitations unnecessarily. Confirm each teammate can read the repository and push a *new branch*. Never share passwords, personal access tokens, SSH private keys, or NERSC one-time passwords.

**Perlmutter:** NERSC account and allocation membership are independently managed. The repository on the source user's scratch path is not automatically accessible to others. Even if V6 datasets and V7 checkpoints can be accessed, `/pscratch/sd/v/vkp42/Node-Zero/runs/` can remain private. For the website, **no access to `runs/` is needed**: frozen evaluation CSVs are bundled in GitHub. Do not use `chmod -R 777` or open entire home/scratch directories. If additional private experiment files are truly needed, first agree on a *small explicit file list*, then Ved can publish sanitized small result CSVs to Git or use a suitable project-shared NERSC directory after checking NERSC group permissions.

## Shiv: install and run the website (Mac/Linux)

```bash
git clone git@github.com:spp169/Node-Zero.git
cd Node-Zero
git fetch origin
git switch -c shiv/final-website origin/ved/final-handoff-20261201

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-demo.txt
python -m streamlit run scripts/Node_Zero.py --server.port 8504
```

Visit `http://localhost:8504`. If the repository is already cloned, skip `git clone`, enter it, and use a clean new worktree or branch after checking `git status --short`. Optional current-market panels need **internet access**, `requirements-research.txt`, and optional local Ollama/Gemma; neither is necessary to demonstrate the recorded portfolio results. If demo checks need dependencies, run `python scripts/check_demo.py` in the same environment used for Streamlit.

**Canonical demo files:**
- `scripts/Node_Zero.py` — Streamlit entrypoint.
- `scripts/nodezero_app.py` — full historical portfolio, stock-rank and GPU dashboard.
- `scripts/pages/` — headline/IPO scenarios, historical AI assistant, optional current market pages.
- `scripts/ui_style.py` — shared visual styles.
- `scripts/check_demo.py` — application smoke checks.
- `demo_data/v7_frozen_2023/ensemble_top20/summary.json` — V7 frozen 2023 return metrics.
- `demo_data/v7_frozen_2023/ensemble_top20/equity_curves.csv` — daily strategy/benchmark equity curves (equivalent to *portfolio curves*, not a file named `daily_portfolio.csv`).
- `demo_data/v7_frozen_2023/ensemble_top20/daily_trades.csv` — actual historical portfolio trade summaries (not a file named `trades.csv`).
- `demo_data/v7_frozen_2023/ensemble_rank.csv` — model's daily percentile ranking output (not a file named `val_predictions.csv`, and not calibrated price-return predictions).
- `results/v7_scaling/final_lr_pairs_30epoch_20261201.csv` and `final_lr_pairs_90epoch_20261201.csv` — verified final paired results.

Take slides screenshots with the actual page visible, including labels saying **historical / 2023 backtest**, the **strategy vs SPY** curve, and **not live financial guidance**. If the app output is unreadable, change browser zoom or app layout, not numerical data.

**Push only Shiv's changes**, for example:
```bash
git status --short
git add scripts/Node_Zero.py scripts/nodezero_app.py scripts/pages scripts/ui_style.py
git diff --cached --check
git commit -m "Improve final Node Zero Streamlit website and demo"
git push -u origin shiv/final-website
```
Open a PR **into `ved/final-handoff-20261201`**, not directly into `main`, so the final research results remain integrated. Include evidence/screenshots in the PR (or links to the team-shared screenshot files). If all teammates are editing the same branch, coordinate before committing to avoid overwriting work.

## Tirth: scientific and presentation check

Use the same clone/fetch instructions but branch as `tirth/final-report-slides` from `origin/ved/final-handoff-20261201`. Read:
`FINAL_PROJECT_REPORT_DRAFT.md`, `FINAL_PRESENTATION_SPEAKER_NOTES.md`, `FINAL_HANDOFF_2026_12_01.md`, `DEMO_README.md`, `results/v7_scaling/`, and `v7_final_evaluation_freeze.json`.

**Key verified claims to use (with appropriate scope):**
| Experiment | Result | Caveat |
|---|---|---|
| Training fixed batch **per GPU** | 4→16 GPU speedup **3.893×**, efficiency **97.3%** | Throughput scaling, not fixed-global-batch strong scaling |
| Repeated fixed **global** batch=16 | 49.99→148.53 trading-date examples/s, **2.971×**, **74.3% efficiency** | Three seeds, warmup excluded |
| Six-checkpoint ensemble inference | 1/4/8 GPUs: **6.278 / 18.168 / 30.657** requests/s | Workload fixed, checkpoint load excluded |
| News ablation, 2022 validation | Price only IC **0.038352**, price+news **0.038408** | Mean difference **+0.000056**, news ahead in 3/6 seeds |
| Final LR, 2022 validation, five seeds | Equal mean IC **0.038848**, separate **0.037588** | Separate minus equal **−0.001261**, separate ahead in 2/5 seeds |
| 90 vs 30 epochs at seed 42 | Best equal IC **0.038569**, best separate IC **0.043052**, unchanged | Independent 90-epoch runs, not checkpoint continuation |
| Frozen 2023 Top-20 | **−17.77%** vs SPY **+25.35%** | Historical backtest, not live/actual trading |

The baseline news ablation and five-seed learning-rate sensitivity are **different experiments**. The project demonstrates strong multi-node systems results but **no positive 2023 held-out strategy return**. Keep fixed-universe survivorship bias, imperfect news timestamp alignment, relation-placeholder limitations, backtesting execution assumptions and lack of a live forecasting/trading system visible.

**Slides:** An editable 15-slide PowerPoint and PDF were generated in the ChatGPT project chat. Those binary files were **not confirmed committed to GitHub**. Obtain them through the shared ChatGPT conversation or request a team-shared copy from Ved; then incorporate *genuine* Shiv dashboard screenshots. Do not claim the PowerPoint is already in the repo. Open a PR into `ved/final-handoff-20261201` for any markdown/text updates; commit binary presentation assets only after confirming the team wants them in Git.

## Quick release gate — no unnecessary GPU reruns

- [ ] Shiv runs the web app locally and provides portfolio + GPU screenshots (true app images).
- [ ] Tirth verifies all slide and report numbers against released files and freeze record.
- [ ] Ved publishes the curated full verified 12-run summary CSV and eight reproducible Slurm scripts from Perlmutter.
- [ ] Targeted tests confirm the optimizer floating-point assertion fix and final LR summarizer.
- [ ] Full numerical tests and demo smoke tests are checked against the **combined release branch**, or any unrun tests are explicitly documented.
- [ ] Website and report PRs are reviewed and integrated into the final release branch.
- [ ] Repository owner/team approves merging the release branch into `main`. Do not merge draft PR #5 prematurely.
- [ ] Verify final course deliverables/submitter and prepare an offline demo screenshot/video fallback.

## Useful links

- [Node Zero repository](https://github.com/spp169/Node-Zero)
- [Final handoff review, draft PR #5](https://github.com/spp169/Node-Zero/pull/5)
- [Final report draft](FINAL_PROJECT_REPORT_DRAFT.md)
- [Presentation speaking notes](FINAL_PRESENTATION_SPEAKER_NOTES.md)
- [Detailed demo guide](DEMO_README.md)

**If you are reading a shared ChatGPT conversation:** The GitHub permissions on the project are not affected by sharing this chat. Each collaborator must use their own authenticated account and must have repo access from the owner.
