import json
import os
import socket
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from nodezero_v7.graph_model import NodeZeroV7Graph, make_optimizer_v7

rank = int(os.environ["SLURM_PROCID"])
world = int(os.environ["SLURM_NTASKS"])
out = Path(os.environ["NZ_SMOKE_OUT"])

torch.cuda.set_device(0)
dist.init_process_group("nccl", rank=rank, world_size=world)

try:
    torch.manual_seed(42)
    model = NodeZeroV7Graph(
        market_features=16,
        news_features=768,
        hidden=64,
        heads=4,
        layers=2,
        max_history=32,
    ).cuda()

    optimizer = make_optimizer_v7(model)
    model = DDP(model, device_ids=[0])

    torch.manual_seed(100 + rank)
    B, S, T, N = 2, 6, 12, 3

    market = torch.randn(B, S, T, 16, device="cuda")
    news = torch.randn(B, S, N, 768, device="cuda")
    news_mask = torch.ones(B, S, N, dtype=torch.bool, device="cuda")
    relation = torch.zeros(B, S, S, 3, device="cuda")
    relation[:, 0, 1, 0] = 1.0
    relation[:, 1, 0, 0] = 1.0
    relation[:, 2, 3, 1] = 0.8

    mask = torch.ones(B, S, dtype=torch.bool, device="cuda")

    # Check graph vs. no-graph with identical model weights.
    model.eval()
    with torch.no_grad():
        enabled = model(market, news, news_mask, relation, mask)
        disabled = model(
            market, news, news_mask,
            torch.zeros_like(relation), mask
        )
        difference = (
            enabled["return_1d"] - disabled["return_1d"]
        ).abs().max().item()

    assert difference > 1e-8, "Graph has no observable influence"

    # Exercise DDP forward, backward, and optimizer update.
    model.train()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        pred = model(market, news, news_mask, relation, mask)
        loss = pred["return_1d"].square().mean()
        loss.backward()

        for p in model.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "Nonfinite gradient"

        optimizer.step()
        assert torch.isfinite(loss), "Nonfinite loss"

    torch.cuda.synchronize()
    dist.barrier()

    result = {
        "rank": rank,
        "node": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(0),
        "ddp_steps": 3,
        "graph_output_difference": difference,
        "status": "PASS",
    }
    (out / f"rank_{rank}.json").write_text(
        json.dumps(result, indent=2)
    )
    print(json.dumps(result), flush=True)

finally:
    dist.destroy_process_group()
