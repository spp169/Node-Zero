"""Scenario math must not be confused with a trained IPO return model."""
import pytest

from scripts.intelligence_engine import project_ipo_scenarios


def test_hypothetical_ipo_upside_downside_and_share_values():
    results = project_ipo_scenarios(
        annual_revenue=100_000_000,
        initial_equity_valuation=1_000_000_000,
        revenue_growth_pct={"Bear": -10, "Base": 20, "Bull": 50},
        future_price_to_sales={"Bear": 4, "Base": 8, "Bull": 12},
        years=1,
        offer_price=20,
    )
    bear, base, bull = results
    assert bear["scenario_change_vs_offer_valuation_pct"] == pytest.approx(-64)
    assert base["scenario_change_vs_offer_valuation_pct"] == pytest.approx(-4)
    assert bull["scenario_change_vs_offer_valuation_pct"] == pytest.approx(80)
    assert bull["implied_price_usd_if_no_dilution"] == pytest.approx(36)
    assert all(not result["measured_prediction"] for result in results)


def test_invalid_ipo_scenarios_rejected():
    with pytest.raises(ValueError):
        project_ipo_scenarios(
            0, 1e9,
            {"Bear": -10, "Base": 20, "Bull": 50},
            {"Bear": 4, "Base": 8, "Bull": 12},
        )
    with pytest.raises(ValueError):
        project_ipo_scenarios(
            1e8, 1e9,
            {"Bear": -100, "Base": 20, "Bull": 50},
            {"Bear": 4, "Base": 8, "Bull": 12},
        )
