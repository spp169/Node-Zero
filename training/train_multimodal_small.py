import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.multimodal_transformer import MultimodalTransformer


def load_split(root, split):
    path = root / f"multimodal_{split}_normalized.npz"

    with np.load(path, allow_pickle=False) as data:
        market = torch.from_numpy(data["market"].copy())
        news = torch.from_numpy(data["news"].copy())
        mask = torch.from_numpy(data["news_mask"].copy())
        labels = torch.from_numpy(data["labels"].copy())

    return TensorDataset(market, news, mask, labels)


@torch.inference_mode()
def evaluate(model, loader, device, mode):
    model.eval()
    loss_sum = 0.0
    correct = 0
    total = 0

    for market, news, mask, labels in loader:
        market = market.to(device)
        news = news.to(device)
        mask = mask.to(device)
        labels = labels.to(device)

        if mode == "price":
            mask = torch.zeros_like(mask)

        logits = model(market, news, mask)
        loss_sum += nn.functional.cross_entropy(
            logits, labels, reduction="sum"
        ).item()
        correct += (logits.argmax(-1) == labels).sum().item()
        total += labels.numel()

    return loss_sum / total, correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["price", "multimodal"],
                        required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(os.environ["SCRATCH"]) / "node-zero"
    data_dir = root / "data/processed/multimodal/clean_v1"

    train = load_split(data_dir, "train")
    val = load_split(data_dir, "val")

    train_loader = DataLoader(
        train, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val, batch_size=64, shuffle=False
    )

    model = MultimodalTransformer(
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=0.01
    )

    train_labels = train.tensors[3]
    majority_class = int(torch.bincount(train_labels).argmax())
    baseline_acc = (
        (val.tensors[3] == majority_class).float().mean().item()
    )

    output_dir = Path("results/experiment_010")
    output_dir.mkdir(parents=True, exist_ok=True)

    best_loss = float("inf")
    history = []
    epochs_without_improvement = 0

    print(
        "Trainable parameters:",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )

    print("Mode:", args.mode, flush=True)
    print("Device:", device, flush=True)
    print("Training samples:", len(train), flush=True)
    print("Validation samples:", len(val), flush=True)
    print("Training-majority class:", majority_class, flush=True)
    print("Validation majority baseline:", baseline_acc, flush=True)

    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        total = 0

        for market, news, mask, labels in train_loader:
            market = market.to(device)
            news = news.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            if args.mode == "price":
                mask = torch.zeros_like(mask)

            optimizer.zero_grad(set_to_none=True)
            logits = model(market, news, mask)
            loss = nn.functional.cross_entropy(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            loss_sum += loss.item() * len(labels)
            total += len(labels)

        val_loss, val_accuracy = evaluate(
            model, val_loader, device, args.mode
        )

        row = {
            "epoch": epoch,
            "train_loss": loss_sum / total,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_loss={row['train_loss']:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_accuracy={val_accuracy:.2%}",
            flush=True,
        )

        if val_loss < best_loss:
            best_loss = val_loss
            epochs_without_improvement = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "mode": args.mode,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "seed": args.seed,
                },
                output_dir / f"{args.mode}_seed{args.seed}_best.pt",
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.patience:
            print(
                f"Early stopping at epoch {epoch}",
                flush=True,
            )
            break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    with (output_dir / f"{args.mode}_seed{args.seed}_history.json").open("w") as f:
        json.dump(history, f, indent=2)

    print("Best validation loss:", round(best_loss, 5))
    print("Training/evaluation runtime:", round(elapsed, 2), "s")
    print("Test set was not evaluated.")
    print("Training completed", flush=True)


if __name__ == "__main__":
    main()
