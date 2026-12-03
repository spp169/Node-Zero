# V7 Large Distributed Training — Profiling Results

## Experimental Setup

- Platform: NERSC Perlmutter
- GPUs: NVIDIA A100
- Architecture: 12-layer multimodal Transformer, hidden dimension 768
- Parallelism: PyTorch DistributedDataParallel (DDP)
- Per-GPU batch size: 1
- Profiler: PyTorch Profiler, CPU and CUDA activities
- Recorded training steps: 4
- Profiled process: Rank 0

### Slurm Jobs

| GPUs | Nodes | Job ID | Status |
|---|---:|---|---|
| 4 | 1 | 62164713 | Completed |
| 16 | 4 | 62164911 | Completed |

Both jobs completed successfully with exit code 0:0.

## GPU Profiling Results

| Measurement | 4 GPUs | 16 GPUs |
|---|---:|---:|
| NCCL all-reduce CUDA duration | 472.628 ms | 1270 ms |
| NCCL share of summed CUDA activity | 52.53% | 75.32% |
| Matrix multiplication CUDA duration | 129.867 ms | 119.659 ms |
| DDP forward CUDA duration | 117.235 ms | 117.212 ms |
| Loss CUDA duration | 9.729 ms | 9.744 ms |
| Sum of self CUDA activity durations | 899.807 ms | 1687 ms |

## Scaling Results Without Profiler Instrumentation

Measurements averaged across epochs 1–9 of separate
10-epoch training runs.

| GPUs | Throughput | Speedup | Efficiency |
|---|---:|---:|---:|
| 4 | 4123.2 targets/sec | 1.000x | 100.0% |
| 8 | 8171.8 targets/sec | 1.982x | 99.1% |
| 16 | 16050.2 targets/sec | 3.893x | 97.3% |

## Key Findings

1. The larger Transformer achieves approximately linear
   training throughput scaling from 4 to 16 GPUs.

2. Accumulated NCCL all-reduce CUDA duration increased
   approximately 2.69x between the profiled 4-GPU and
   16-GPU configurations.

3. Matrix multiplication and DDP forward CUDA durations
   were similar across these two configurations.

4. Communication activity becomes more prominent in the
   16-GPU profile, even though the separate, unprofiled
   training experiment shows high scaling efficiency.

5. The experiment successfully exercised multi-node DDP
   across four Perlmutter GPU nodes.

## Limitations

- The profiler measurements come from four recorded
  training steps on rank 0.
- Reported NCCL percentages are shares of summed CUDA
  activity durations, not percentages of wall-clock time.
- Communication can overlap with GPU computation.
- Profiler overhead means profiled training performance
  should not be compared directly with unprofiled throughput.
- Batch size per GPU was constant, so this is
  fixed-per-GPU-batch-size scaling rather than strict
  fixed-global-batch strong scaling.
- NCCL activity does not by itself establish the exact
  non-overlapped communication overhead.
- This was a performance experiment and did not alter
  the frozen 2023 portfolio evaluation.

## Reproduction

Training:
- scripts/train_v7_ddp.py
- slurm/large_scaling_4gpu.sbatch
- slurm/large_scaling_8gpu.sbatch
- slurm/large_scaling_16gpu.sbatch

Profiling:
- scripts/profile_v7_ddp.py
- slurm/v7_profile_4gpu.sbatch
- slurm/v7_profile_16gpu.sbatch

Raw profiler traces and training logs remain on Perlmutter.
