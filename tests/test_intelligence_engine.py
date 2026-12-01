from scripts.intelligence_engine import analyze_news, analyze_ipo
import pytest

def test_positive_direct_and_mixed_competitor():
    r = analyze_news('NVIDIA raises guidance following strong demand for AI infrastructure', 'NVDA', '2023-07-03', cutoff='2023-07-03')
    assert 'Positive' in r['text_sentiment']
    assert r['paper_signal'].startswith('ABSTAIN')
    assert any(x['ticker']=='AMD' and 'Mixed' in x['possible_effect'] for x in r['affected'])

def test_time_leakage_blocked():
    with pytest.raises(ValueError, match='future-information'):
        analyze_news('NVIDIA raises guidance following strong demand', 'NVDA', '2026-11-26', cutoff='2026-11-25')

def test_old_forecast_not_current_trade():
    r=analyze_news('NVIDIA raises guidance following strong demand', 'NVDA','2023-07-03', forecast_return=.03, cutoff='2023-07-03')
    assert 'HISTORICAL' in r['paper_signal']

def test_ipo_missing_data_abstains():
    r=analyze_ipo('ExampleAI','AI / software',None,None,None,None)
    assert r['price_to_sales'] is None
    assert 'NO AUTOMATIC' in r['assessment']

def test_ipo_multiple_and_invalid_inputs():
    assert analyze_ipo('ExampleAI','AI / software',25,2e9,30e9,35)['price_to_sales']==15
    with pytest.raises(ValueError):
        analyze_ipo('ExampleAI','AI / software',25,0,30e9,35)

def test_unlisted_ticker_is_allowed_as_scenario_without_fabricated_company():
    result = analyze_news(
        "NEWIPO announces expansion after a strong demand forecast",
        "NEWIPO", "2023-07-03", cutoff="2023-07-03",
    )
    assert result["company"] == "NEWIPO"
    assert result["industry"].startswith("Unclassified")
    assert result["affected"][0]["possible_effect"].startswith("Uncertain")
    assert result["paper_signal"].startswith("ABSTAIN")
    assert len(result["affected"]) == 1


def test_competing_company_not_assumed_to_fall_from_good_apple_news():
    result = analyze_news(
        "Apple raises guidance on strong demand for devices",
        "MSFT", "2023-07-03", cutoff="2023-07-03",
    )
    assert result["recognized_companies_in_headline"] == ["AAPL"]
    assert result["selected_ticker_named_in_headline"] is False
    assert result["affected"][0]["possible_effect"].startswith("Uncertain")
    assert "NO VALIDATED FORECAST" in result["paper_signal"]


def test_company_detection_respects_word_boundaries():
    from scripts.intelligence_engine import identify_named_companies
    assert identify_named_companies("Microsoft and Apple announce results") == ["AAPL", "MSFT"]
    assert "AAPL" not in identify_named_companies("Pineapples grew in April")


def test_invalid_custom_stock_ticker_rejected():
    with pytest.raises(ValueError, match="valid stock ticker"):
        analyze_news(
            "A source reports strong demand for chipmakers",
            "<script>", "2023-07-03", cutoff="2023-07-03",
        )
