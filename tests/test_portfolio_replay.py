"""Tests for historical account replay, including the packaged V7 results."""
from pathlib import Path

import pandas as pd
import pytest

from scripts.portfolio_replay import build_account_replay


def test_account_values_are_scaled_from_indexed_backtest():
    equity = pd.DataFrame([
        {"asof_date": "2023-01-04", "Top20": 0.9, "SPY": 1.1},
        {"asof_date": "2023-01-03", "Top20": 1.1, "SPY": 1.02},
    ])
    replay = build_account_replay(equity, 10000)
    assert replay["account_value_usd"].tolist() == pytest.approx([11000, 9000])
    assert replay["benchmark_value_usd"].tolist() == pytest.approx([10200, 11000])
    assert replay["period_pnl_usd"].tolist() == pytest.approx([1000, -2000])
    assert replay["cumulative_pnl_usd"].tolist() == pytest.approx([1000, -1000])


def test_bad_capital_rejected():
    equity = pd.DataFrame([{"asof_date": "2023-01-03", "Top20": 1, "SPY": 1}])
    for capital in (-1, 0, float("nan")):
        with pytest.raises(ValueError):
            build_account_replay(equity, capital)


def test_frozen_bundle_matches_official_portfolio_summary():
    root = Path(__file__).resolve().parents[1] / "demo_data/v7_frozen_2023"
    import json
    equity = pd.read_csv(root / "ensemble_top20/equity_curves.csv")
    summary = json.loads((root / "ensemble_top20/summary.json").read_text())
    replay = build_account_replay(equity, 10000)
    expected = summary["results"]["Top20"]["ending_growth_of_one"] * 10000
    assert replay.iloc[-1]["account_value_usd"] == pytest.approx(expected)
    assert len(replay) == summary["results"]["Top20"]["periods"]
    assert replay["asof_date"].is_unique
