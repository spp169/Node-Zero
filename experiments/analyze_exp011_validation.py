"""Analyze Experiment 011 validation data only."""
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from models.multimodal_transformer import MultimodalTransformer


def metrics(actual, predicted):
    matrix = np.bincount(
        actual * 2 + predicted, minlength=4
    ).reshape(2, 2)
    support = matrix.sum(axis=1)
    recall = np.divide(
        matrix.diagonal(), support,
        out=np.zeros(2, dtype=float), where=support > 0,
    )
    denominator = matrix.sum(axis=0) + support
    f1 = np.divide(
        2 * matrix.diagonal(), denominator,
        out=np.zeros(2, dtype=float), where=denominator > 0,
    )
    return {
        "samples": len(actual),
        "accuracy": float((actual == predicted).mean()),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion_matrix": matrix.tolist(),
    }


def main():
    torch.set_num_threads(2)
    data_dir = (
        Path(os.environ["SCRATCH"])
        / "node-zero/data/processed/multimodal/exp011"
    )

    with np.load(
        data_dir / "multimodal_train_normalized.npz",
        allow_pickle=False,
    ) as data:
        majority = int(np.bincount(data["labels"]).argmax())

    with np.load(
        data_dir / "multimodal_val_normalized.npz",
        allow_pickle=False,
    ) as data:
        market = torch.from_numpy(data["market"].copy())
        news = torch.from_numpy(data["news"].copy())
        mask = torch.from_numpy(data["news_mask"].copy())
        actual = data["labels"].copy()
        stocks = data["stocks"].copy()
        dates = data["dates"].copy()

    assert len(actual) == 126
    assert set(np.unique(stocks)) == {0, 1}
    assert set(np.unique(actual)).issubset({0, 1})

    groups = {
        "ALL": np.ones(len(actual), dtype=bool),
        "AAPL": stocks == 0,
        "MSFT": stocks == 1,
    }
    report = {
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
        "settings": {
            "d_model": 64, "num_heads": 4,
            "num_layers": 2, "dropout": 0.3,
        },
        "class_mapping": {"0": "DOWN", "1": "UP"},
        "stock_mapping": {"0": "AAPL", "1": "MSFT"},
        "training_majority_class": majority,
        "baselines": {},
        "runs": [],
    }
    for name, select in groups.items():
        report["baselines"][name] = {
            "training_majority": metrics(
                actual[select],
                np.full(select.sum(), majority),
            ),
            "always_up": metrics(
                actual[select],
                np.ones(select.sum(), dtype=int),
            ),
        }

    prediction_rows = []
    for seed in [42, 123, 456, 789, 2026]:
        predictions = {}
        run = {"seed": seed, "models": {}, "paired": {}}

        for mode in ["price", "multimodal"]:
            checkpoint = (
                Path("results/experiment_011")
                / f"{mode}_seed{seed}_best.pt"
            )
            saved = torch.load(
                checkpoint, map_location="cpu", weights_only=True
            )
            assert saved["seed"] == seed and saved["mode"] == mode

            model = MultimodalTransformer(**report["settings"])
            model.load_state_dict(saved["model"], strict=True)
            model.eval()

            parts = []
            with torch.inference_mode():
                for start in range(0, len(actual), 64):
                    stop = start + 64
                    batch_mask = mask[start:stop]
                    if mode == "price":
                        batch_mask = torch.zeros_like(batch_mask)
                    parts.append(model(
                        market[start:stop],
                        news[start:stop],
                        batch_mask,
                    ))

            logits = torch.cat(parts)
            assert torch.isfinite(logits).all()
            predicted = logits.argmax(-1).numpy()
            accuracy = float((actual == predicted).mean())
            loss = F.cross_entropy(
                logits, torch.from_numpy(actual)
            ).item()
            assert abs(accuracy - saved["val_accuracy"]) < 1e-6
            assert abs(loss - saved["val_loss"]) < 1e-4

            predictions[mode] = predicted
            run["models"][mode] = {
                "selected_epoch": saved["epoch"],
                "validation_loss": loss,
                "groups": {
                    name: metrics(actual[select], predicted[select])
                    for name, select in groups.items()
                },
            }

        for name, select in groups.items():
            price_correct = predictions["price"][select] == actual[select]
            multi_correct = predictions["multimodal"][select] == actual[select]
            fixed = int((~price_correct & multi_correct).sum())
            harmed = int((price_correct & ~multi_correct).sum())
            run["paired"][name] = {
                "fixed": fixed,
                "harmed": harmed,
                "both_correct": int((price_correct & multi_correct).sum()),
                "both_wrong": int((~price_correct & ~multi_correct).sum()),
            }
            print(
                f"seed={seed} {name}: "
                f"price={price_correct.mean():.2%}, "
                f"multimodal={multi_correct.mean():.2%}, "
                f"fixed={fixed}, harmed={harmed}"
            )

        for i in range(len(actual)):
            prediction_rows.append({
                "seed": seed,
                "sample_index": i,
                "date": str(dates[i]),
                "stock": {0: "AAPL", 1: "MSFT"}[int(stocks[i])],
                "actual": int(actual[i]),
                "price_prediction": int(predictions["price"][i]),
                "multimodal_prediction": int(predictions["multimodal"][i]),
            })
        report["runs"].append(run)

    parent = Path("results/validation_analysis")
    parent.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="exp011_", dir=str(parent)))

    with (output / "metrics.json").open("x") as file:
        json.dump(report, file, indent=2)
    with (output / "predictions.csv").open("x", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(prediction_rows[0])
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    print("\nSaved analysis:", output)
    print("Dates are recorded as stored; their meaning still needs auditing.")
    print("Test data was not opened. Original experiments were unchanged.")


if __name__ == "__main__":
    main()