"""Validate 30-epoch 16-GPU depth summaries before publication."""
import json

import pytest

from scripts import summarize_v7_depth_full16gpu as depth


def make_rows(n=30):
    return [
        {
            "epoch": epoch,
            "world_size": 16,
            "max_steps": 0,
            "train_epoch_seconds": 10,
            "train_date_examples": 100,
            "train_valid_stock_targets": 10000,
            "date_examples_per_second": 10,
            "peak_gpu_memory_gb": 12,
            "val_daily_spearman_ic": 0.01 + epoch / 10000,
        }
        for epoch in range(n)
    ]


def test_depth_summary_computes_full_run_without_test_leakage(tmp_path, monkeypatch):
    monkeypatch.setattr(depth, "ROOT", tmp_path)
    output = tmp_path / "runs" / "sample" / "metrics.jsonl"
    output.parent.mkdir(parents=True)
    output.write_text(
        "".join(json.dumps(r) + "\n" for r in make_rows())
    )
    summary, epochs = depth.read_completed_run(output, 6, 42, 100)
    assert summary["epochs_completed"] == 30
    assert summary["gpus"] == 16
    assert summary["aggregate_date_examples_per_second"] == pytest.approx(10)
    assert summary["aggregate_stock_targets_per_second"] == pytest.approx(1000)
    assert summary["best_epoch_zero_based"] == 29
    assert len(epochs) == 30
    assert "test" not in " ".join(summary).lower()


def test_incomplete_job_not_misrepresented_as_measured(tmp_path, monkeypatch):
    monkeypatch.setattr(depth, "ROOT", tmp_path)
    output = tmp_path / "runs" / "sample" / "metrics.jsonl"
    output.parent.mkdir(parents=True)
    output.write_text(
        "".join(json.dumps(r) + "\n" for r in make_rows(29))
    )
    with pytest.raises(ValueError, match="30 completed epochs"):
        depth.read_completed_run(output, 18, 123, 999)
