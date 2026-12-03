"""Check training-log provenance for the paired GPU learning-rate study."""
import json
from pathlib import Path

import pytest

from scripts.summarize_v7_lr_16gpu import summarize_run


def make_epochs(news_lr=0.0001, n=30):
    return [{
        "epoch": epoch,
        "world_size": 16,
        "max_steps": 0,
        "price_lr": 0.0003,
        "news_lr": news_lr,
        "news_used": True,
        "train_epoch_seconds": 10.0,
        "train_date_examples": 160,
        "val_daily_spearman_ic": 0.01 + epoch * 0.00001,
        "peak_gpu_memory_gb": 13.0,
    } for epoch in range(n)]


def test_completed_ablation_is_reported(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in make_epochs()))
    result = summarize_run(path, "separate", 42)
    assert result["epochs_completed"] == 30
    assert result["steady_dates_per_second"] == pytest.approx(16.0)
    assert result["best_epoch_zero_based"] == 29
    assert result["news_lr"] == pytest.approx(0.0001)


def test_wrong_lr_or_incomplete_run_rejected(tmp_path):
    path = tmp_path / "metrics.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in make_epochs(0.0003)))
    with pytest.raises(ValueError, match="News learning rate"):
        summarize_run(path, "separate", 42)

    path.write_text("".join(json.dumps(r) + "\n" for r in make_epochs(n=29)))
    with pytest.raises(ValueError, match="30 complete"):
        summarize_run(path, "separate", 42)
