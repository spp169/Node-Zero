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

## Completed 4/8/16-GPU communication comparison

The following three NERSC Slurm jobs **completed with exit code 0:0** and produced raw JSON files: **62382779** (4 GPUs, one node, 22 s); **62383404** (8 GPUs, two nodes, 22 s); **62383474** (16 GPUs, four nodes, 26 s). Each job used 10 warm-up collectives, 30 timed iterations per trial, and 3 trials per message size. Values are means of per-trial *slowest-rank* latency, not model throughput.

| Payload | 4 GPUs, 1 node (ms) | 8 GPUs, 2 nodes (ms) | 16 GPUs, 4 nodes (ms) |
|---|---:|---:|---:|
| 1 MiB | 0.057900 | 0.179248 | 0.313889 |
| 16 MiB | 0.179687 | 0.475532 | 0.725368 |
| 64 MiB | 0.566866 | 1.703542 | 1.842251 |

The per-message trial sample SDs (ms) are recorded in [`nccl_summary.csv`](nccl_summary.csv). Raw provenance: [4-GPU JSON](nccl_4gpu_62382779.json), [8-GPU JSON](nccl_8gpu_62383404.json), and [16-GPU JSON](nccl_16gpu_62383474.json). The summarizer is [`scripts/summarize_nccl_collectives.py`](../../scripts/summarize_nccl_collectives.py).

At a fixed 64-MiB payload, observed latency rose from **0.566866 ms (4 GPUs)** to **1.842251 ms (16 GPUs)**. Increasing participant count and crossing node boundaries can affect the collective, but these single-job measurements cannot isolate causes, topology effects, or network contention. **Do not interpret this as V7 model scaling or as NCCL physical bus bandwidth.** The existing team V7 training/inference scaling experiments measure different workloads and should remain separate.

## Repeatability follow-up

Two repeatability array tasks of job **62387375** were confirmed **COMPLETED (0:0)**, each in 22 seconds. Their output JSON files report Slurm job IDs **62387375** and **62387824**, 4 GPUs, 10 trials, and 200 timed iterations per trial. A third task (**62387375_2**) was last observed pending for priority; its final outcome is **unverified**. The two existing files remain in the user's NERSC scratch space; they have **not** been published as repository artifacts.

The user ran [`scripts/summarize_nccl_repeatability.py`](../../scripts/summarize_nccl_repeatability.py) on the two files. The following values are **preliminary and supplied from its CSV output**, not an independently revalidated or published three-job dataset:

| Payload | Independent jobs | Mean of job means (ms) | Between-job sample SD (ms) |
|---|---:|---:|---:|
| 1 MiB | 2 | 0.054489 | 0.000706 |
| 16 MiB | 2 | 0.179565 | 0.000563 |
| 64 MiB | 2 | 0.546907 | 0.000586 |

These longer runs have different benchmark settings and **must not be pooled directly** with the 4/8/16-GPU comparison. Two jobs are insufficient to make a strong across-job reliability claim. A third job is optional follow-up, not a blocker for review of the finished dashboard and original nine-row comparison.

## Scope of the final handoff

The finished, reproducible results for this contribution are the three dashboard pages and the **tracked 4/8/16-GPU NCCL measurements**. The preliminary repeatability outputs remain separately labeled. No further GPU allocation is necessary for the handoff; team integration requires explicit reviewer approval.
