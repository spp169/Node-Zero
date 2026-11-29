# V7 Large — Fixed-Global-Batch Training Scaling

## Setup

- NERSC Perlmutter A100 GPUs
- V7 Large: 12 layers, hidden dimension 768
- FinBERT news inputs enabled
- Global batch size: 16
- GPU configurations: 4, 8, 16
- 20 training steps per epoch, two epochs
- Second epoch used for preliminary scaling comparison
- Training time excludes rank-0 validation

## Results

| GPUs | Batch/GPU | Dates/s | Speedup | Efficiency | Peak GiB |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 45.98 | 1.000x | 100.0% | 23.94 |
| 8 | 2 | 83.31 | 1.812x | 90.6% | 12.80 |
| 16 | 1 | 114.99 | 2.501x | 62.5% | 7.22 |

## Interpretation

Training throughput increased with GPU count while
parallel efficiency declined at the smaller per-GPU batches.

The 16-GPU configuration achieved approximately 2.50x
speedup relative to four GPUs, corresponding to 62.5%
parallel efficiency.

This contrasts with the earlier fixed-per-GPU-batch
experiment, which achieved 97.3% efficiency.

## Limitations

- Short performance benchmark, not full model convergence.
- Second-epoch measurements only; repeated trials would
  provide more reliable variability estimates.
- Dataset samples may vary between distributed configurations.
- Communication overhead was not isolated from GPU utilization.
- Validation metrics from these short runs are not model
  quality comparisons.

## Slurm jobs

- 4 GPUs: 62234225
- 8 GPUs: 62235882
- 16 GPUs: 62235885
