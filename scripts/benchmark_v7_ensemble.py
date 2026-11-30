"""Benchmark frozen six-model ensemble execution.

Whole ensemble members are assigned to GPU ranks.
Includes historical input preparation, model execution,
percentile ranking and distributed score aggregation.
Excludes checkpoint loading from timed request latency.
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("GPU allocation required")

    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device_index = 0 if torch.cuda.device_count() == 1 else local

    torch.cuda.set_device(device_index)
    device = torch.device("cuda", device_index)

    if world > 1:
        dist.init_process_group("nccl")

    manifest = json.loads(
        Path("v7_final_evaluation_freeze.json").read_text()
    )
    checkpoints = manifest["checkpoints"]

    assert len(checkpoints) == 6
    assert world in (1, 4, 8)

    ds = V6NewsDataset(
        "data/processed/v6_price_only",
        "val",
        "data/processed/v6_multimodal/news_index",
        use_news=True
    )

    assert args.samples <= len(ds)

    relation = ds.relation.float().to(device)

    models = []

    t0 = time.perf_counter()

    for index, member in enumerate(checkpoints):
        if index % world != rank:
            continue

        path = Path(member["checkpoint"])
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=True
        )
        cfg = checkpoint["args"]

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
        models.append(model)

    torch.cuda.synchronize(device)
    load_seconds = time.perf_counter() - t0

    def infer(index):
        item = ds[index]
        b = {
            key: item[key].unsqueeze(0).to(device)
            for key in (
                "market", "news", "news_mask", "asset_mask"
            )
        }

        valid = b["asset_mask"][0].bool()
        count = int(valid.sum())

        if count < 2:
            raise ValueError("Insufficient eligible stocks")

        total = torch.zeros(
            ds.s, dtype=torch.float32, device=device
        )

        with torch.inference_mode():
            for model in models:
                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.bfloat16
                ):
                    pred = model(
                        b["market"].float(),
                        b["news"].float(),
                        b["news_mask"],
                        relation,
                        asset_mask=b["asset_mask"],
                    )

                scores = pred["return_1d"][0].float()[valid]
                order = torch.argsort(scores, stable=True)
                pct = torch.empty_like(scores)
                pct[order] = (
                    torch.arange(
                        1, count + 1,
                        device=device,
                        dtype=torch.float32
                    ) / count
                )
                total[valid] += pct

            if world > 1:
                dist.all_reduce(total, op=dist.ReduceOp.SUM)

        return total / len(checkpoints)

    # CUDA warm-up, including NCCL rank aggregation.
    for i in range(2):
        infer(i)

    if world > 1:
        dist.barrier()

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()

    for _ in range(args.repeats):
        for index in range(args.samples):
            infer(index)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0

    stats = torch.tensor(
        [
            elapsed,
            load_seconds,
            torch.cuda.max_memory_allocated(device) / 1024**3
        ],
        dtype=torch.float64,
        device=device
    )

    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)

    if rank == 0:
        elapsed, load_seconds, memory = stats.tolist()
        requests = args.samples * args.repeats

        result = {
            "gpus": world,
            "ensemble_models": len(checkpoints),
            "historical_dates": args.samples,
            "repeats": args.repeats,
            "total_ensemble_requests": requests,
            "ensemble_requests_per_second": requests / elapsed,
            "mean_full_ensemble_request_ms":
                1000 * elapsed / requests,
            "max_rank_model_loading_seconds": load_seconds,
            "max_rank_peak_gpu_memory_gib": memory,
            "split": "2022_validation",
            "method": (
                "Whole-model ensemble parallelism; "
                "validation-date inputs, model forward, "
                "per-date percentile ranks and NCCL aggregation "
                "included in request timing. "
                "Checkpoint/model loading measured separately. "
                "No market feed, portfolio trading or serialization."
            )
        }

        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))

        print(json.dumps(result, indent=2), flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
