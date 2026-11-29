"""Benchmark fixed-workload V7 inference on 1/4/8/16 GPUs.

Uses real historical validation inputs and a frozen trained checkpoint.
No optimizer, no training, no portfolio evaluation.
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from nodezero_v6.news_dataset import V6NewsDataset
from nodezero_v7.model import NodeZeroV7


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--samples", type=int, default=240)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an allocated GPU.")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if a.samples <= 0 or a.repeats <= 0:
        raise ValueError("samples and repeats must be positive")
    if a.samples % world:
        raise ValueError("Sample count must divide GPU count")

    if torch.cuda.device_count() == 1:
        local_rank = 0

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    if world > 1:
        dist.init_process_group("nccl")

    checkpoint = torch.load(
        a.checkpoint, map_location="cpu", weights_only=True
    )
    cfg = checkpoint["args"]

    ds = V6NewsDataset(
        "data/processed/v6_price_only",
        "val",
        "data/processed/v6_multimodal/news_index",
        use_news=not cfg.get("no_news", False),
    )

    if a.samples > len(ds):
        raise ValueError("Not enough validation dates")

    model = NodeZeroV7(
        market_features=ds.f,
        news_features=768,
        hidden=cfg["hidden"],
        layers=cfg["layers"],
        heads=cfg["heads"],
        max_history=max(128, ds.window),
    ).to(device)

    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    relation = ds.relation.float().to(device)

    # Preload the assigned historical examples on the CPU.
    # This avoids filesystem reads during the timed measurements.
    indices = list(range(rank, a.samples, world))
    batches = [ds[i] for i in indices]

    def forward(batch):
        b = {
            k: v.unsqueeze(0).to(device, non_blocking=True)
            for k, v in batch.items()
        }
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            return model(
                b["market"].float(),
                b["news"].float(),
                b["news_mask"],
                relation,
                asset_mask=b["asset_mask"],
            )

    # Warm up the CUDA runtime and kernels.
    with torch.inference_mode():
        for _ in range(10):
            forward(batches[0])

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    # Measure a single in-memory request already on the GPU.
    b0 = {
        k: v.unsqueeze(0).to(device)
        for k, v in batches[0].items()
    }

    def gpu_forward():
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16
        ):
            return model(
                b0["market"].float(),
                b0["news"].float(),
                b0["news_mask"],
                relation,
                asset_mask=b0["asset_mask"],
            )

    with torch.inference_mode():
        for _ in range(10):
            gpu_forward()

        torch.cuda.synchronize(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for _ in range(30):
            gpu_forward()
        end_event.record()
        torch.cuda.synchronize(device)

        gpu_latency_ms = start_event.elapsed_time(end_event) / 30

    # Measure a fixed global workload, including transfers
    # and model execution but excluding data preparation,
    # checkpoint loading, and CSV output.
    if world > 1:
        dist.barrier()

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for _ in range(a.repeats):
            for batch in batches:
                forward(batch)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    stat = torch.tensor(
        [
            elapsed,
            len(batches) * a.repeats,
            gpu_latency_ms,
            torch.cuda.max_memory_allocated(device) / 1024**3,
        ],
        device=device,
        dtype=torch.float64,
    )

    if world > 1:
        elapsed_t = stat[0].clone()
        count_t = stat[1].clone()
        latency_t = stat[2].clone()
        memory_t = stat[3].clone()

        dist.all_reduce(elapsed_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(count_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(latency_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(memory_t, op=dist.ReduceOp.MAX)

        stat = torch.stack([
            elapsed_t,
            count_t,
            latency_t / world,
            memory_t,
        ])

    if rank == 0:
        seconds, total, latency, memory = stat.tolist()

        result = {
            "gpus": world,
            "samples_per_repeat": a.samples,
            "repeats": a.repeats,
            "total_inference_requests": int(total),
            "elapsed_seconds_max_rank": seconds,
            "requests_per_second": total / seconds,
            "gpu_resident_forward_ms_mean_ranks": latency,
            "peak_gpu_memory_gib_max_rank": memory,
            "checkpoint": a.checkpoint,
            "split": "val",
            "method": (
                "Fixed global workload, per-rank partitioned dates; "
                "CPU inputs prepared before timing; timed section "
                "includes device transfer and forward; "
                "excludes checkpoint load, dataset preparation, "
                "and CSV serialization."
            ),
        }

        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))

        print("BENCHMARK_RESULT")
        print(json.dumps(result, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
