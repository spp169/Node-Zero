"""Checkpoint-free NCCL all-reduce microbenchmark for NERSC Perlmutter.

This measures isolated collective latency on synthetic CUDA tensors.
It does NOT measure V7 training, checkpoint inference, or GPU utilization.
Launch with srun; one rank must be bound to one GPU.
"""
import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--sizes-mib", nargs="+", type=int, default=[1, 16, 64])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world < 2:
        raise ValueError("Run with at least 2 distributed GPU processes")
    if any(v <= 0 for v in args.sizes_mib):
        raise ValueError("All sizes must be positive")
    if min(args.warmup, args.iterations, args.trials) <= 0:
        raise ValueError("Warmup, iterations, and trials must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a Slurm GPU allocation")

    # sbatch binds each rank to a single GPU via CUDA_VISIBLE_DEVICES.
    device_index = 0 if torch.cuda.device_count() == 1 else local_rank
    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)
    dist.init_process_group("nccl", init_method="env://")

    results = []
    try:
        for size_mib in args.sizes_mib:
            numel = size_mib * 1024 * 1024 // 4  # float32
            tensor = torch.ones(numel, device=device, dtype=torch.float32)
            timings_ms = []

            for _ in range(args.trials):
                for _ in range(args.warmup):
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                torch.cuda.synchronize(device)
                dist.barrier()
                start = time.perf_counter()
                for _ in range(args.iterations):
                    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
                torch.cuda.synchronize(device)
                local_elapsed = time.perf_counter() - start

                # Job wall-time is bounded by the slowest rank.
                max_elapsed = torch.tensor([local_elapsed], device=device)
                dist.all_reduce(max_elapsed, op=dist.ReduceOp.MAX)
                timings_ms.append(max_elapsed.item() * 1000 / args.iterations)
                dist.barrier()

            mean_ms = statistics.mean(timings_ms)
            # One-way payload per all-reduce; NOT interconnect bus bandwidth.
            payload_gib_s = (size_mib / 1024) / (mean_ms / 1000)
            results.append({
                "message_mib": size_mib,
                "per_trial_ms_per_collective": timings_ms,
                "mean_ms_per_collective": mean_ms,
                "sample_sd_ms": statistics.stdev(timings_ms) if len(timings_ms) > 1 else None,
                "payload_gib_per_s": payload_gib_s,
            })
            if rank == 0:
                print(
                    f"SIZE={size_mib} MiB MEAN={mean_ms:.3f} ms "
                    f"PAYLOAD_RATE={payload_gib_s:.3f} GiB/s",
                    flush=True,
                )
    finally:
        dist.destroy_process_group()

    if rank == 0:
        output = {
            "method": "Synthetic NCCL all_reduce SUM, float32; max rank wall-time; "
                      "no dataset or trained checkpoint; measures isolated collectives",
            "gpu_count": world,
            "hostname": os.uname().nodename,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "pytorch": torch.__version__,
            "cuda": torch.version.cuda,
            "warmup": args.warmup,
            "iterations_per_trial": args.iterations,
            "trials": args.trials,
            "results": results,
        }
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2) + "\n")
        print("BENCHMARK_RESULT " + str(path), flush=True)


if __name__ == "__main__":
    main()
