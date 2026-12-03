# V7 Large — Distributed Inference Scaling

## Experimental setup

- Platform: NERSC Perlmutter, NVIDIA A100 GPUs
- Model: V7 Large, 12-layer Transformer, hidden dimension 768
- Checkpoint: `runs/v7_news_16gpu_large_62112205/best.pt`
- Data: Historical 2022 validation inputs
- GPU counts: 1, 4, 8, 16
- Fixed workload: 240 dates repeated three times (720 requests)
- Inference only: No gradients or optimizer updates

## Results

| GPUs | Requests/s | Speedup | Efficiency | Forward ms |
|---:|---:|---:|---:|---:|
| 1 | 39.63 | 1.000x | 100.0% | 24.723 |
| 4 | 158.74 | 4.006x | 100.1% | 24.723 |
| 8 | 317.27 | 8.006x | 100.1% | 24.733 |
| 16 | 632.11 | 15.951x | 99.7% | 24.731 |

## Findings

The fixed-workload inference benchmark achieved nearly linear
aggregate throughput scaling, reaching approximately 99.7%
efficiency at 16 GPUs relative to the measured 1-GPU baseline.

Single-request GPU-resident forward time remained around
24.7 milliseconds across configurations.

## Limitations

- This benchmark uses one trained V7 checkpoint replicated
  across GPUs, not simultaneous execution of all six ensemble models.
- Independent dates are distributed across GPU processes.
- Dataset preparation and checkpoint loading are excluded.
- The throughput timing includes CPU-to-GPU transfer and forward
  execution, but not output serialization.
- The separately measured GPU-resident forward benchmark
  excludes input transfer.
- Results are steady-state measurements, not live service latency.
- Historical inputs are reused; no current-market prediction
  accuracy or trading profitability is established.
- Performance may differ for larger batches, concurrent users,
  and other workloads.

## Reproduction

- `scripts/benchmark_v7_inference.py`
- `slurm/v7_infer_1gpu.sbatch`
- `slurm/v7_infer_4gpu.sbatch`
- `slurm/v7_infer_8gpu.sbatch`
- `slurm/v7_infer_16gpu.sbatch`
