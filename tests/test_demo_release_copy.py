"""Release-copy integrity checks for Node Zero's portable dashboard.

These checks are quick and deliberately independent of GPU availability.
"""
from pathlib import Path

from scripts.intelligence_engine import analyze_news


ROOT = Path(__file__).resolve().parents[1]


def contents(relative):
    return (ROOT / relative).read_text(encoding="utf-8")


def test_official_demo_entrypoint_and_copy():
    entry = contents("scripts/Node_Zero.py")
    guide = contents("DEMO_README.md")
    assert "runpy.run_path" in entry
    assert "scripts/Node_Zero.py" in guide
    assert "optional" in guide.lower()
    assert "Gemma is not deployed" not in guide
    assert "does NOT currently call Gemma" not in guide
    assert "48-hour live feed" not in guide


def test_shared_metric_theme_has_no_duplicate_css_blocks():
    for page in [
        "scripts/nodezero_app.py",
        "scripts/pages/1_Financial_Intelligence.py",
        "scripts/pages/2_2026_Market_Research.py",
        "scripts/pages/4_Historical_AI_Assistant.py",
    ]:
        source = contents(page)
        assert "from ui_style import apply_theme" in source
        assert "apply_theme()" in source
        assert "NODEZERO_CONTRAST_FIX_V1" not in source
        assert "NODEZERO_READABLE_METRICS" not in source


def test_demo_separates_paper_replay_and_v7_backtest():
    guide = contents("DEMO_README.md")
    assert "58-day" in guide
    assert "245 held-out" in guide
    assert "−0.35%" in guide
    assert "−17.77%" in guide


def test_user_return_assumption_is_not_trade_signal():
    scenario = analyze_news(
        headline="NVIDIA raises guidance on strong AI chip demand",
        primary_ticker="NVDA",
        published_at="2026-11-30",
        forecast_return=0.10,
        cutoff="2026-11-30",
    )
    assert "BUY" not in scenario["paper_signal"]
    assert "SELL" not in scenario["paper_signal"]
    assert "HYPOTHETICAL" in scenario["paper_signal"] or "HISTORICAL" in scenario["paper_signal"]
    assert "no buy/sell signal" in scenario["reason"]
