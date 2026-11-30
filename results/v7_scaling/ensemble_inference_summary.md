# Frozen six-checkpoint ensemble inference

All three jobs completed on NERSC Perlmutter, using the frozen V7 Large checkpoints and 2022 validation dates. Each configuration processed the same 12 historical dates for 5 repetitions, totaling 60 full-ensemble requests. Reported request timing includes data preparation, all required model forwards, percentile-rank aggregation and NCCL communication, but excludes checkpoint loading, external market feeds, portfolio execution and serialization.

| GPUs allocated | Requests/second | Mean latency (ms/request) | Speedup vs 1 GPU |
|---:|---:|---:|---:|
| 1 | 6.278 | 159.279 | 1.000x |
| 4 | 18.168 | 55.041 | 2.894x |
| 8 | 30.657 | 32.619 | 4.883x |

With six checkpoints, the eight-GPU configuration assigns model execution to six ranks; two ranks hold no checkpoint but still participate in distributed score aggregation. These are whole-ensemble request latency measurements, not the separate 720-request replicated single-checkpoint throughput benchmark.

Original Slurm jobs: 62314206 (1 GPU), 62314954 (4 GPUs), 62314955 (8 GPUs).
