# Independent NCCL communication benchmark — Tirth

## Scope and provenance

This is a checkpoint-free, synthetic CUDA communication microbenchmark, **not** V7 model training, inference, or forecasting evaluation. It measures `torch.distributed.all_reduce(..., SUM)` on float32 tensors across distributed ranks, taking the **maximum elapsed wall-clock time among ranks**. Numbers reflect application-level collective timing; the reported GiB/s is **message payload divided by collective time**, not physical interconnect or NCCL bus bandwidth.

- Platform: NERSC Perlmutter; GPU type requested: NVIDIA A100.
- Submitted Slurm job: **62382779**, completed successfully (exit `0:0`).
- Configuration: 4 GPUs on one node, 10 warm-up collectives, 30 timed collectives per trial, 3 trials per message size.
- Software captured by benchmark: PyTorch `2.13.0+cu130`, CUDA `13.0`.
- Timestamp recorded in result: `2026-12-02T00:23:05.974844+00:00`.
- Raw result: [`nccl_4gpu_62382779.json`](nccl_4gpu_62382779.json).
- Reproduction code: [`scripts/benchmark_nccl_collectives.py`](../../scripts/benchmark_nccl_collectives.py).
- Slurm launcher: [`slurm/tirth_nccl_collectives.sbatch`](../../slurm/tirth_nccl_collectives.sbatch).

## Completed 4-GPU measurements

| Message size | Trial 1 (ms) | Trial 2 (ms) | Trial 3 (ms) | Mean (ms) | Sample SD (ms) | Payload / time (GiB/s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 MiB | 0.059770 | 0.058021 | 0.055908 | 0.057900 | 0.001934 | 16.866 |
| 16 MiB | 0.179649 | 0.179623 | 0.179788 | 0.179687 | 0.000089 | 86.957 |
| 64 MiB | 0.553542 | 0.554816 | 0.592238 | 0.566866 | 0.021983 | 110.255 |

Measured payload throughput increases with message size, while per-collective latency also increases. This is consistent with fixed overhead being amortized over a larger payload; a mechanistic explanation would require additional instrumentation. The 64-MiB trials show more variability than the 16-MiB trials.

## Limitations

- Only **one Slurm job** and **three short trials** at 4 GPUs; these data do not establish across-job variability or robust confidence intervals.
- Results describe an isolated synthetic all-reduce, not the non-overlapped NCCL overhead of V7 training. Communication and computation can overlap in actual training.
- One-node results should not be compared as if they had the same network topology as multi-node results.
- Workload, tensor dtype, CUDA/NCCL version, job placement, and concurrent cluster traffic affect timing.
- No trained checkpoint, news data, 2023 evaluation set, or investment performance is involved.

## Multi-node follow-ups

- 8 GPU / two-node job **62383404**: submitted, last observed pending.
- 16 GPU / four-node job **62383474**: submitted, last observed pending.

Do not infer results for these configurations before their output JSON files have been checked. The planned comparison should report per-collective latency and variability **at the same message size**, with node topology disclosed. Do not describe total throughput speedup from these collective-latency tests as model scaling.
