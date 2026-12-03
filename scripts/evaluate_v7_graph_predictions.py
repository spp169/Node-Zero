
"""Generate V7 graph-aware validation forecasts and price charts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from nodezero_v7.graph_dataset import V7GraphNewsDataset
from nodezero_v7.graph_model import NodeZeroV7Graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--tickers", nargs="+",
        default=["AAPL", "AMD", "NVDA", "MSFT", "TSLA"]
    )
    args = parser.parse_args()

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=True
    )
    config = checkpoint["args"]

    dataset = V7GraphNewsDataset(
        config["data"],
        "val",
        news_index=config["news_index"],
        relationships_csv=config["relationships_csv"],
        use_news=not config["no_news"],
    )

    model = NodeZeroV7Graph(
        market_features=dataset.f,
        news_features=768,
        hidden=config["hidden"],
        heads=config["heads"],
        layers=config["layers"],
        max_history=max(128, dataset.window),
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    root = Path(config["data"])
    manifest = json.loads((root / "manifest.json").read_text())
    tickers = manifest["tickers"]
    dates = np.load(root / "dates.npy", allow_pickle=False)
    dates = dates.astype("datetime64[D]").astype(str)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    rows = []
    offset = 0

    with torch.inference_mode():
        for batch in loader:
            predictions = model(
                batch["market"].float(),
                batch["news"].float(),
                batch["news_mask"],
                batch["relation"].float(),
                asset_mask=batch["asset_mask"],
            )

            p1 = predictions["return_1d"].float().numpy()
            p5 = predictions["return_5d"].float().numpy()
            close = batch["reference_close"].float().numpy()
            y1 = batch["returns_1d"].float().numpy()
            y5 = batch["returns_5d"].float().numpy()
            valid = batch["asset_mask"].bool().numpy()

            for b in range(len(p1)):
                date_index = int(dataset.indices[offset + b])
                asof_date = dates[date_index]

                for j, ticker in enumerate(tickers):
                    if not valid[b, j]:
                        continue

                    values = (
                        close[b, j], p1[b, j], p5[b, j],
                        y1[b, j], y5[b, j]
                    )
                    if not np.isfinite(values).all():
                        continue

                    reference = float(close[b, j])
                    predicted_1d = reference * float(np.exp(p1[b, j]))
                    actual_1d = reference * float(np.exp(y1[b, j]))
                    predicted_5d = reference * float(np.exp(p5[b, j]))
                    actual_5d = reference * float(np.exp(y5[b, j]))

                    rows.append({
                        "asof_date": asof_date,
                        "ticker": ticker,
                        "reference_close": reference,
                        "pred_return_1d": float(p1[b, j]),
                        "actual_return_1d": float(y1[b, j]),
                        "pred_price_1d": predicted_1d,
                        "actual_price_1d": actual_1d,
                        "pred_price_5d": predicted_5d,
                        "actual_price_5d": actual_5d,
                    })

            offset += len(p1)

    if not rows:
        raise RuntimeError("No eligible validation predictions.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Exclusive creation preserves any prior predictions.
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    pred = np.array([r["pred_price_1d"] for r in rows])
    actual = np.array([r["actual_price_1d"] for r in rows])
    reference = np.array([r["reference_close"] for r in rows])

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": checkpoint["epoch"],
        "split": "val",
        "forecast_rows": len(rows),
        "stocks": len(set(r["ticker"] for r in rows)),
        "price_mae_1d": float(np.mean(abs(pred - actual))),
        "naive_price_mae_1d": float(
            np.mean(abs(reference - actual))
        ),
    }

    metrics_path = out.with_name(out.stem + "_metrics.json")
    with metrics_path.open("x") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for ticker in args.tickers:
        records = sorted(
            (r for r in rows if r["ticker"] == ticker),
            key=lambda r: r["asof_date"],
        )
        if not records:
            print("No predictions for:", ticker)
            continue

        dates_x = [r["asof_date"] for r in records]
        actual_y = [r["actual_price_1d"] for r in records]
        pred_y = [r["pred_price_1d"] for r in records]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates_x, actual_y, label="Actual next-day close")
        ax.plot(dates_x, pred_y, label="Predicted next-day close")
        ax.set_title(f"{ticker} — V7 Graph-Aware Validation Forecast")
        ax.set_xlabel("Forecast as-of date (2022)")
        ax.set_ylabel("Stock price (USD)")
        ax.legend()
        ax.grid(alpha=0.25)
        ax.tick_params(axis="x", rotation=45)
        ax.xaxis.set_major_locator(
            plt.MaxNLocator(8)
        )
        fig.tight_layout()

        figure_path = out.with_name(
            f"{out.stem}_{ticker}_actual_vs_predicted.png"
        )
        if figure_path.exists():
            raise FileExistsError(figure_path)
        fig.savefig(figure_path, dpi=180)
        plt.close(fig)

    print(json.dumps(summary, indent=2))
    print("Predictions:", out)
    print("Charts generated:", len(args.tickers))


if __name__ == "__main__":
    main()
