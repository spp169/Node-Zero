# V7 price-only baseline

Six 16-GPU price-only experiments completed on December 5, 2026.

## Results

- Completed seeds: 6/6
- Total recorded epochs: 72
- Mean best validation Rank IC: 0.032859
- Sample standard deviation: 0.003845
- Allocated GPU-hours: 2.28
- News disabled
- Graph disabled

## Files

- configurations/: original Slurm scripts
- metrics/: original per-epoch JSONL metrics
- slurm_accounting.txt: Slurm completion and resource records
- results_summary.csv: extracted best validation results

The configurations preserve the original Perlmutter paths.
Reproduction requires access to the corresponding datasets,
repository code, and NERSC environment.

The results represent 2022 validation checkpoint selection,
not a new held-out test or trading profitability assessment.
No frozen 2023 results were modified.
