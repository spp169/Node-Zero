import os
import sys
import time
import argparse
from pathlib import Path
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.price_transformer import PriceTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--global-batch", type=int, default=256)
    args = parser.parse_args()

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    dist.init_process_group(
        backend="nccl",
        timeout=timedelta(minutes=10)
    )

    try:
        assert args.global_batch % world_size == 0
        batch_size = args.global_batch // world_size

        torch.manual_seed(42)

        root = Path(os.environ["SCRATCH"]) / "node-zero"
        data = np.load(root / "data/processed/market_train.npz")

        x = torch.from_numpy(data["X"].astype(np.float32))
        y = torch.from_numpy(data["y"].astype(np.int64))

        dataset = TensorDataset(x, y)

        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=42
        )

        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=0
        )

        model = PriceTransformer().to(device)
        model = DDP(model, device_ids=[local_rank])

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4
        )
        criterion = nn.CrossEntropyLoss()

        if rank == 0:
            print("=== NODE ZERO DDP TRAINING ===", flush=True)
            print("GPUs:", world_size, flush=True)
            print("Global batch:", args.global_batch, flush=True)
            print("Per-GPU batch:", batch_size, flush=True)
            print("Dataset samples:", len(dataset), flush=True)

        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()

        for epoch in range(args.epochs):
            sampler.set_epoch(epoch)
            model.train()

            local_loss = torch.zeros(2, device=device)

            for bx, by in loader:
                bx = bx.to(device)
                by = by.to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(bx)
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()

                local_loss[0] += loss.detach() * len(by)
                local_loss[1] += len(by)

            dist.all_reduce(local_loss, op=dist.ReduceOp.SUM)

            if rank == 0:
                avg_loss = (
                    local_loss[0] / local_loss[1]
                ).item()
                print(
                    f"Epoch {epoch + 1}: "
                    f"train_loss={avg_loss:.4f}",
                    flush=True
                )

        torch.cuda.synchronize()
        dist.barrier()
        elapsed = torch.tensor(
            [time.perf_counter() - start],
            device=device
        )
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)

        if rank == 0:
            print(
                f"Distributed runtime: {elapsed.item():.3f}s",
                flush=True
            )
            print(
                "Peak GPU memory:",
                round(
                    torch.cuda.max_memory_allocated()
                    / 1024**3, 3
                ),
                "GiB",
                flush=True
            )
            print("DDP training completed", flush=True)

    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
