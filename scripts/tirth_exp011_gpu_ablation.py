"""Independent Experiment 011 price/news ablation; NOT full V7 training.

Four independent Slurm ranks train paired price-only and multimodal classifiers
from the same initial weights and minibatch order per seed. No DDP is used.
Validation is for model selection; accuracy is NOT held-out test performance.
"""
import argparse
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class PriceNewsClassifier(nn.Module):
    def __init__(self, hidden=128, layers=2, heads=4):
        super().__init__()
        self.price_in = nn.Linear(16, hidden)
        self.position = nn.Parameter(torch.zeros(1, 30, hidden))
        encoder = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=heads, dim_feedforward=hidden * 4,
            dropout=0.1, batch_first=True, activation="gelu",
        )
        self.price_encoder = nn.TransformerEncoder(
            encoder, num_layers=layers, enable_nested_tensor=False
        )
        self.news_in = nn.Linear(768, hidden)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2),
            nn.GELU(), nn.Linear(hidden // 2, 1),
        )

    def forward(self, market, news, news_mask, use_news):
        h = self.price_encoder(self.price_in(market) + self.position)[:, -1]
        if use_news:
            mask = news_mask.unsqueeze(-1)
            pooled = (news * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            h = h + self.news_in(pooled) * news_mask.any(dim=1, keepdim=True)
        return self.head(h).squeeze(-1)


def read_split(path, device):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("market", "news", "news_mask", "labels")}
        dates = data["dates"].copy()
    n = len(arrays["labels"])
    if any(len(array) != n for array in arrays.values()):
        raise ValueError("Inconsistent array lengths: " + str(path))
    if arrays["market"].shape[1:] != (30, 16) or arrays["news"].shape[1:] != (16, 768):
        raise ValueError("Unexpected Experiment 011 feature dimensions")
    if arrays["news_mask"].shape != (n, 16):
        raise ValueError("Invalid news mask shape")
    if not np.isfinite(arrays["market"]).all() or not np.isfinite(arrays["news"]).all():
        raise ValueError("Nonfinite features")
    if not np.isin(arrays["labels"], [0, 1]).all():
        raise ValueError("Expected binary 0/1 labels")
    return (
        torch.from_numpy(arrays["market"]).to(device),
        torch.from_numpy(arrays["news"]).to(device),
        torch.from_numpy(arrays["news_mask"]).to(device),
        torch.from_numpy(arrays["labels"].astype(np.float32)).to(device),
        dates,
    )


@torch.no_grad()
def evaluate(model, split, use_news, batch_size):
    model.eval()
    market, news, mask, labels, _ = split
    loss_sum = 0.0
    correct = 0
    pred_positive = 0
    for start in range(0, len(labels), batch_size):
        sl = slice(start, start + batch_size)
        logits = model(market[sl], news[sl], mask[sl], use_news)
        loss_sum += F.binary_cross_entropy_with_logits(
            logits, labels[sl], reduction="sum"
        ).item()
        predictions = (logits >= 0)
        correct += (predictions == labels[sl].bool()).sum().item()
        pred_positive += predictions.sum().item()
    return {
        "val_loss": loss_sum / len(labels),
        "val_accuracy": correct / len(labels),
        "val_pred_positive_fraction": pred_positive / len(labels),
    }


def run_one(train, val, args, seed, use_news, device, outdir):
    # Paired conditions start from the same initial parameters and sample order.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(device)
    model = PriceNewsClassifier(args.hidden, args.layers, args.heads).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    market, news, mask, labels, _ = train
    best_loss = float("inf")
    best = None
    stale = 0
    total_steps = 0
    start_time = time.monotonic()
    records = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        generator = torch.Generator(device="cpu").manual_seed(seed + epoch)
        order = torch.randperm(len(labels), generator=generator).to(device)
        epoch_loss = 0.0
        for idx in order.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                logits = model(market[idx], news[idx], mask[idx], use_news)
                loss = F.binary_cross_entropy_with_logits(logits, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
            total_steps += 1
            if args.smoke_test:
                break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        metrics = evaluate(model, val, use_news, args.batch_size)
        record = {"epoch": epoch, "train_loss_per_batch_weighted": epoch_loss / (
            min(args.batch_size, len(labels)) if args.smoke_test else len(labels)
        ), **metrics}
        records.append(record)
        if metrics["val_loss"] < best_loss - 1e-5:
            best_loss = metrics["val_loss"]
            best = dict(record)
            stale = 0
        else:
            stale += 1
        if args.smoke_test or stale >= args.patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.monotonic() - start_time
    result = {
        "experiment": "exp011_independent_paired_price_news_ablation",
        "not_full_v7": True,
        "validation_used_for_early_stopping": True,
        "not_held_out_test_accuracy": True,
        "seed": seed, "condition": "price_news" if use_news else "price_only",
        "rank": int(os.environ.get("SLURM_PROCID", "0")),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "hidden": args.hidden, "layers": args.layers, "heads": args.heads,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_samples": len(train[3]), "validation_samples": len(val[3]),
        "training_steps": total_steps, "elapsed_seconds": seconds,
        "training_steps_per_second": total_steps / seconds,
        "peak_gpu_memory_gib": (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0
        ),
        "epochs_run": len(records), "best_validation_epoch": best,
        "history": records,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    filename = outdir / f"seed_{seed}_{result['condition']}.json"
    filename.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "result": str(filename), "seed": seed, "condition": result["condition"],
        "steps": total_steps, "elapsed_seconds": round(seconds, 3),
        "best_val_accuracy": best["val_accuracy"],
    }), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789])
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.hidden, args.layers, args.heads) < 1:
        p.error("All training dimensions and iteration counts must be positive")
    if args.hidden % args.heads:
        p.error("hidden must be divisible by heads")
    rank = int(os.environ.get("SLURM_PROCID", "0"))
    world = int(os.environ.get("SLURM_NTASKS", "1"))
    if world != 1 and world != len(args.seeds):
        p.error("Expected one rank per independent seed")
    if world != 1:
        seeds = [args.seeds[rank]]
    else:
        seeds = args.seeds if not args.smoke_test else args.seeds[:1]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"rank={rank} device={device} seeds={seeds}", flush=True)
    train = read_split(args.data / "multimodal_train_normalized.npz", device)
    val = read_split(args.data / "multimodal_val_normalized.npz", device)
    if np.intersect1d(np.unique(train[4]), np.unique(val[4])).size:
        raise ValueError("Train and validation dates overlap")
    print(f"train={len(train[3])} val={len(val[3])}", flush=True)
    for seed in seeds:
        for use_news in (False, True):
            run_one(train, val, args, seed, use_news, device, args.out)


if __name__ == "__main__":
    main()
