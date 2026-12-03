# Node Zero — Final Research-Justified GPU Experiments

**Status: scripts prepared on GitHub; NOT submitted by ChatGPT.**
The user must run `sbatch` inside their own authorized Perlmutter session.
Do not run duplicate jobs, and do not report metrics before they exist.

## Completed depth experiments (November 30, 2026)

Slurm confirmed COMPLETED/0:0 for:
- 16 GPUs, 30 full epochs: 6 layers seed 42 (62316421),
  6 layers seed 123 (62316441), 18 layers seed 42 (62316442),
  18 layers seed 123 (62316443).
- 4 GPUs, short experiment: 18 layers seed 42 (62324481).
- 4 GPUs, 12 epochs with maximum 80 steps: 6 layers
  (62324685), 12 layers (62324686), 18 layers (62325103).

First extract **actual** measurements with:

```bash
cd "$SCRATCH/Node-Zero"
module load pytorch
python -m pytest tests -q
python scripts/summarize_v7_depth_regular4gpu.py
python scripts/summarize_v7_depth_full16gpu.py
```

The complete 16-GPU depth log validator rejects missing epochs,
incorrect GPU counts or max-steps settings. Inspect the summary
CSV files and raw JSONL logs before presenting numbers.

## Optional final 16-GPU controlled learning-rate study

**Research question:** Does giving the news feature branch a smaller
learning rate (0.0001) than the price branch (0.0003) improve 2022
validation Spearman IC, compared with both using 0.0003?

All four runs use identical V7 Large architecture (12 layers,
hidden 768, 8 heads), the same frozen train/validation split,
16 GPUs (4 nodes), full 30 epochs, per-GPU batch 1, 2022
validation checkpoint selection and fixed paired seeds 42 and
123. 2023 held-out data are **not used** for this ablation.

| Variant | Price LR | News LR | Seed | Script |
|---|---:|---:|---:|---|
| Separate | 0.0003 | 0.0001 | 42 | slurm/v7_lr_separate_seed42.sbatch |
| Equal | 0.0003 | 0.0003 | 42 | slurm/v7_lr_equal_seed42.sbatch |
| Separate | 0.0003 | 0.0001 | 123 | slurm/v7_lr_separate_seed123.sbatch |
| Equal | 0.0003 | 0.0003 | 123 | slurm/v7_lr_equal_seed123.sbatch |

**IMPORTANT:** Review your remaining individual allocation with
`iris` and any other queued jobs with `squeue -u "$USER"`
before submitting. Requesting 4 nodes for at most 1 hour
per script yields at most approximately **16 regular GPU node-hours
across all four runs**, if they use their full allocated time.
Actual charges depend on run duration, Slurm policies and any
other project usage. The jobs may finish substantially earlier;
do **not** pad their runtime or run them solely to increase usage.

```bash
cd "$SCRATCH/Node-Zero"
module load pytorch
git pull --ff-only origin ved/price-rag-16gpu
python -m pytest tests -q
"$HOME/nodezero_ui_env/bin/python" scripts/check_demo.py
iris
squeue -u "$USER"

# Only if the preceding tests pass, allocation permits,
# and these exact experiments have not already been submitted:
mkdir -p logs
sbatch slurm/v7_lr_separate_seed42.sbatch
sbatch slurm/v7_lr_equal_seed42.sbatch
sbatch slurm/v7_lr_separate_seed123.sbatch
sbatch slurm/v7_lr_equal_seed123.sbatch

squeue -u "$USER"
```

On completion, collect Slurm job IDs and exit codes using
`sacct -j <comma-separated-IDs> --format=JobID,JobName%35,State,Elapsed,ExitCode -X`
and run:

```bash
python scripts/summarize_v7_lr_16gpu.py
```

Only after the four validated metrics are found will the
script produce `results/v7_scaling/news_learning_rate_16gpu_paired.csv`.
The separate summary file is
`results/v7_scaling/news_learning_rate_16gpu.csv`.
The Streamlit Distributed GPU Results tab will display them
when those small CSVs are explicitly committed.

Do not claim the treatment improves investment returns based on
two-seed 2022 validation IC. Present it as a small, controlled
optimizer sensitivity experiment with limitations.

## What not to do

- Do not burn compute allocation just to increase `iris` consumption.
- Do not rerun equivalent experiments without a new hypothesis.
- Do not use the held-out 2023 test to select hyperparameters.
- Do not run untested relationship-graph code against zero-valued
  inputs and claim graph learning.
- Do not promise a future IPO prediction from a frozen V7 universe.
- Do not push large raw checkpoints, generated news headlines,
  private datasets or logs to GitHub.

**Presentation framing:** We used GPU time to test model size,
runtime scaling, memory, validation behavior and learning-rate
effects. The 2023 investment strategy underperformed even though
the HPC training system executed successfully.
