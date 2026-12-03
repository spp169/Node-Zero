# V7 Large Distributed Scaling

Architecture: 12 Transformer layers, hidden size 768.
Platform: NERSC Perlmutter, NVIDIA A100 GPUs.
Training: 10 epochs, 1 batch item per GPU.

Measurements average epochs 1–9.

| GPUs | Nodes | Targets/sec | Speedup | Efficiency |
|---|---:|---:|---:|---:|
| 4 | 1 | 4123.2 | 1.000x | 100.0% |
| 8 | 2 | 8171.8 | 1.982x | 99.1% |
| 16 | 4 | 16050.2 | 3.893x | 97.3% |

Slurm job IDs:
- 4 GPU: 62129040
- 8 GPU: 62129042
- 16 GPU: 62129045
- 16 GPU NCCL diagnostics: 62129069

These are fixed-per-GPU-batch-size throughput measurements,
not strict fixed-global-batch strong scaling.

The NCCL diagnostic run successfully loaded the AWS Libfabric
plugin using aws-ofi-nccl and the cxi provider. Collective
communication time was not measured separately.

The 2023 held-out financial evaluation remains unchanged.
