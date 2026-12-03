"""Synthetic, network-free tests for the December 2026 final LR summary.

These fixtures are deliberately synthetic and never represent measured research
results. Real metrics must come from full Slurm runs on Perlmutter.
"""
import json

import pytest

from scripts import summarize_v7_final_20261201 as final


def _rows(epochs, news_lr):
    return [
        {
            "epoch": e,
            "world_size": 16,
            "max_steps": 0,
            "price_lr": 0.0003,
            "news_lr": news_lr,
            "news_used": True,
            "relations_used": False,
            "val_daily_spearman_ic": 0.01 + e / 10000,
            "train_epoch_seconds": 5.0,
            "train_date_examples": 100,
            "peak_gpu_memory_gb": 7.0,
        }
        for e in range(epochs)
    ]


def _save(root, variant, seed, epochs, job_id, rows):
    old_root = final.ROOT
    try:
        final.ROOT = root
        path = final.metrics_path(variant, seed, epochs, job_id)
    finally:
        final.ROOT = old_root
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_30_epoch_complete_validates_and_reports(monkeypatch, tmp_path):
    _save(tmp_path, "equal", 7, 30, 62340567, _rows(30, 0.0003))
    monkeypatch.setattr(final, "ROOT", tmp_path)
    row = final.summarize("equal", 7, 30, 62340567)
    assert row["epochs_completed"] == 30
    assert row["best_epoch_zero_based"] == 29
    assert row["steady_dates_per_second"] == pytest.approx(20.0)
    assert row["news_lr"] == pytest.approx(0.0003)


def test_rejects_missing_epoch(monkeypatch, tmp_path):
    _save(tmp_path, "separate", 17, 30, 62340570, _rows(29, 0.0001))
    monkeypatch.setattr(final, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="30 sequential"):
        final.summarize("separate", 17, 30, 62340570)


def test_rejects_wrong_learning_rate(monkeypatch, tmp_path):
    _save(tmp_path, "separate", 101, 30, 62340573, _rows(30, 0.0003))
    monkeypatch.setattr(final, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="News LR mismatch"):
        final.summarize("separate", 101, 30, 62340573)


def test_90_epoch_comparison_uses_distinct_ranges(monkeypatch, tmp_path):
    _save(tmp_path, "equal", 42, 90, 62340574, _rows(90, 0.0003))
    monkeypatch.setattr(final, "ROOT", tmp_path)
    row = final.summarize("equal", 42, 90, 62340574)
    assert row["best_epoch_zero_based"] == 89
    assert row["best_after30_2022_validation_ic"] > row["best_first30_2022_validation_ic"]


def test_unknown_job_id_is_rejected():
    with pytest.raises(ValueError, match="Unknown job specification"):
        final.metrics_path("equal", 7, 30, 99999999)
