"""Small CPU development run. Uses training and validation data only."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from models.model import MarketTransformer, ModelConfig


def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0

    with torch.inference_mode():
        for inputs, labels in loader:
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits, labels, reduction="sum"
            )
            total_loss += loss.item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)

    return total_loss / count, correct / count


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)

    with np.load("data/processed/aapl_development.npz") as data:
        train_x = torch.from_numpy(data["train_x"].copy())
        train_y = torch.from_numpy(data["train_y"].copy())
        validation_x = torch.from_numpy(data["validation_x"].copy())
        validation_y = torch.from_numpy(data["validation_y"].copy())

    train_loader = DataLoader(
        TensorDataset(train_x, train_y),
        batch_size=64,
        shuffle=True,
    )
    validation_loader = DataLoader(
        TensorDataset(validation_x, validation_y),
        batch_size=128,
        shuffle=False,
    )

    # Select the constant prediction using training labels only.
    majority_class = train_y.bincount(minlength=3).argmax().item()
    baseline = (validation_y == majority_class).float().mean().item()
    print(f"Training majority class: {['DOWN', 'FLAT', 'UP'][majority_class]}")
    print(f"Majority baseline validation accuracy: {baseline:.2%}")

    # Small development model; the proposal-sized model comes later.
    config = ModelConfig(
        features=train_x.shape[2],
        window=train_x.shape[1],
        width=32,
        heads=4,
        layers=1,
        dropout=0.1,
    )
    model = MarketTransformer(config)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-3, weight_decay=0.01
    )

    output = Path("outputs/aapl_small_best.pt")
    output.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")

    for epoch in range(1, 6):
        model.train()
        training_loss = 0.0
        count = 0

        for inputs, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Nonfinite training loss.")

            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=1.0,
                error_if_nonfinite=True,
            )
            optimizer.step()

            training_loss += loss.item() * len(labels)
            count += len(labels)

        validation_loss, validation_accuracy = evaluate(
            model, validation_loader
        )
        print(
            f"Epoch {epoch}: "
            f"train_loss={training_loss / count:.4f}, "
            f"val_loss={validation_loss:.4f}, "
            f"val_accuracy={validation_accuracy:.2%}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "config": asdict(config),
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "majority_baseline_accuracy": baseline,
                    "seed": 42,
                    "development_only": True,
                },
                output,
            )

    print("Best checkpoint by validation loss:", output)
    print("Test set was not evaluated.")


if __name__ == "__main__":
    main()