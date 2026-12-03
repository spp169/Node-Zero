# V7 Graph Ablation — Seven 16-GPU Experiments

Seven completed PyTorch DDP experiments on NERSC Perlmutter.

- Hardware: 16 NVIDIA A100 GPUs across four nodes per run
- Training seeds: 42 and 123
- Configurations: graph enabled and disabled
- Training lengths: 12, 30, and 180 epochs
- Total nominal node-hours: 4.613
- Total allocated GPU-hours: 18.453
- Training metrics: `metrics/`
- Reproduction scripts: `configurations/`
- Experiment summary: `results_summary.csv`

All runs were completed on December 2, 2026.

## Interpretation

The graph extension showed small improvements in best
2022 validation Spearman IC across matched seeds.
These results do not establish profitability or
independent out-of-sample generalization.

GPU-hours and node-hours are calculated from Slurm
allocated resources and elapsed time, not actual NERSC billing.

Scripts contain environment-specific dataset paths and
require access to the corresponding NERSC datasets.
Original checkpoints, datasets, and frozen 2023
evaluation artifacts are not included.
