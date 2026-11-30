"""Convert frozen indexed historical equity curves to hypothetical dollar balances.

This is a scaling of recorded backtest values, not live accounting.
"""
import math

import pandas as pd


def build_account_replay(equity: pd.DataFrame, starting_capital: float) -> pd.DataFrame:
    """Return one row per historical signal date with dollar-denominated values."""
    capital = float(starting_capital)
    if not math.isfinite(capital) or capital <= 0:
        raise ValueError("Starting capital must be positive and finite.")
    required = {"asof_date", "Top20", "SPY"}
    if not required.issubset(equity.columns):
        raise ValueError(f"Missing equity columns: {sorted(required - set(equity.columns))}")

    data = equity.sort_values("asof_date").reset_index(drop=True).copy()
    if data.empty or data["asof_date"].duplicated().any():
        raise ValueError("Expected unique nonempty historical signal dates.")

    for column in ("Top20", "SPY"):
        data[column] = pd.to_numeric(data[column], errors="raise")
        if not (data[column].gt(0) & data[column].map(math.isfinite)).all():
            raise ValueError(f"{column} contains invalid equity growth.")

    data["account_value_usd"] = capital * data["Top20"]
    data["benchmark_value_usd"] = capital * data["SPY"]
    previous = data["account_value_usd"].shift(1).fillna(capital)
    data["period_pnl_usd"] = data["account_value_usd"] - previous
    data["cumulative_pnl_usd"] = data["account_value_usd"] - capital
    return data
