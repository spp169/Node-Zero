import json
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from nodezero_v2.model import NodeZeroV2
from nodezero_v6.news_dataset import V6NewsDataset

DEVICE = torch.device("cuda")
DATA = "data/processed/v6_price_only"
NEWS = "data/processed/v6_multimodal/news_index"

CHECKPOINTS = {
    "FinBERT": "runs/v6_news_4gpu_full_62072282/best.pt",
    "No-news": "runs/v6_nonews_4gpu_full_62072283/best.pt",
}

dataset = V6NewsDataset(DATA, "val", NEWS, use_news=True)
loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
relation = dataset.relation.float().to(DEVICE)

models = {}

for name, path in CHECKPOINTS.items():
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    args = checkpoint["args"]

    model = NodeZeroV2(
        market_features=dataset.f,
        news_features=768,
        hidden=args["hidden"],
        heads=args["heads"],
        layers=args["layers"],
        max_history=max(128, dataset.window),
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    models[name] = model

stats = defaultdict(lambda: [0.0, 0.0, 0])

def accumulate(name, group, prediction, actual, close, mask):
    n = int(mask.sum().item())
    if n == 0:
        return

    diff = prediction[mask] - actual[mask]
    price_diff = close[mask] * (
        torch.exp(prediction[mask]) - torch.exp(actual[mask])
    )

    item = stats[(name, group)]
    item[0] += float(diff.square().sum().item())
    item[1] += float(price_diff.abs().sum().item())
    item[2] += n

with torch.inference_mode():
    for batch in loader:
        b = {key: value.to(DEVICE) for key, value in batch.items()}

        valid = b["asset_mask"].bool()
        covered = b["news_mask"].any(dim=-1) & valid

        groups = {
            "All": valid,
            "With news": covered,
            "Without news": valid & ~covered,
        }

        actual = b["returns_1d"].float()
        close = b["reference_close"].float()

        predictions = {"Zero-return": torch.zeros_like(actual)}

        for name, model in models.items():
            news_mask = b["news_mask"]
            if name == "No-news":
                news_mask = torch.zeros_like(news_mask)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(
                    b["market"].float(),
                    b["news"].float(),
                    news_mask,
                    relation,
                    asset_mask=valid,
                )

            predictions[name] = output["return_1d"].float()

        for name, pred in predictions.items():
            for group, mask in groups.items():
                accumulate(name, group, pred, actual, close, mask)

print(f"{'Model':<14} {'Group':<14} {'Targets':>8} {'RMSE':>11} {'Price MAE':>12}")
print("-" * 65)

for group in ("All", "With news", "Without news"):
    for name in ("Zero-return", "No-news", "FinBERT"):
        squared, absolute, count = stats[(name, group)]
        rmse = (squared / count) ** 0.5
        mae = absolute / count

        print(
            f"{name:<14} {group:<14} {count:>8} "
            f"{rmse:>11.6f} {mae:>12.4f}"
        )

    print("-" * 65)

report = {}
for (name, group), (sq, ab, n) in stats.items():
    report[f"{name}|{group}"] = {
        "targets": n,
        "rmse": (sq / n) ** 0.5,
        "price_mae": ab / n,
    }

out = Path("runs/v6_news_coverage_analysis.json")
out.write_text(json.dumps(report, indent=2))
print("Saved:", out)
