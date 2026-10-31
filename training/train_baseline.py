import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.price_transformer import PriceTransformer

root = Path(os.environ["SCRATCH"]) / "node-zero"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type != "cuda":
    raise RuntimeError("This training job requires a CUDA GPU")

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)

def load_data(split):
    data = np.load(root / f"data/processed/market_{split}.npz")
    x = torch.from_numpy(data["X"].astype(np.float32))
    y = torch.from_numpy(data["y"].astype(np.int64))
    return DataLoader(
        TensorDataset(x, y),
        batch_size=64,
        shuffle=(split == "train"),
        num_workers=0
    )

train_loader = load_data("train")
val_loader = load_data("val")

model = PriceTransformer().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)

start = time.perf_counter()
results = []

for epoch in range(1, 6):
    model.train()
    total_loss = 0.0
    total = 0

    for x, y in train_loader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        total += len(y)

    model.eval()
    correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            val_loss += loss_fn(logits, y).item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            val_total += len(y)

    row = [
        epoch,
        total_loss / total,
        val_loss / val_total,
        correct / val_total
    ]
    results.append(row)

    print(
        f"Epoch {epoch}: train_loss={row[1]:.4f} "
        f"val_loss={row[2]:.4f} "
        f"val_accuracy={row[3]:.4f}",
        flush=True
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start
print(f"Training runtime: {elapsed:.2f} seconds", flush=True)
print(
    f"Peak GPU memory: "
    f"{torch.cuda.max_memory_allocated()/1024**3:.2f} GiB",
    flush=True
)

out = root / "results"
out.mkdir(parents=True, exist_ok=True)

np.savetxt(
    out / "baseline_history.csv",
    np.asarray(results),
    delimiter=",",
    header="epoch,train_loss,val_loss,val_accuracy",
    comments=""
)

torch.save(
    model.state_dict(),
    root / "checkpoints/price_transformer_baseline.pt"
)

print("Saved training history and checkpoint", flush=True)
