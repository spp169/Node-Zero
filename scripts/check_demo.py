"""Check the complete portable Node Zero Streamlit demo.

Run with the same Python environment as Streamlit:
    python scripts/check_demo.py
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    "scripts/Node_Zero.py",
    "scripts/pages/1_Financial_Intelligence.py",
    "scripts/pages/2_2026_Market_Research.py",
    "scripts/pages/4_Historical_AI_Assistant.py",
    "scripts/pages/5_Current_Market_Research.py",
]


def start(page):
    app = AppTest.from_file(str(ROOT / page), default_timeout=60).run()
    assert not app.exception, (page, [e.message for e in app.exception])
    print("PASS: loads", page)
    return app


def metric(app, label):
    items = [item.value for item in app.metric if item.label == label]
    assert len(items) == 1, f"Expected one metric {label}; got {items}"
    return items[0]


def main():
    app = start(PAGES[0])
    assert metric(app, "Simulated account value") == "$8,223.38"
    assert any("V7 Top-20 Strategy" in x.value for x in app.subheader)
    print("PASS: launch entrypoint, naming and historical backtest visible")
    capital = [x for x in app.number_input if x.label == "Starting capital ($)"]
    assert len(capital) == 1
    capital[0].set_value(20000.0)
    app.run()
    assert not app.exception
    assert metric(app, "Simulated account value") == "$16,446.75"
    print("PASS: dollar account replay responds to capital input")

    financial = start(PAGES[1])
    company_choices = [x for x in financial.selectbox if x.label == "Primary affected company"][0]
    assert len(company_choices.options) >= 100, "Model universe is not in company selector"
    print("PASS: financial intelligence recognizes full frozen V7 stock universe")
    [x for x in financial.text_area if x.label == "News text"][0].set_value(
        "NVIDIA reports strong demand for its latest AI accelerators"
    )
    financial.run()
    [x for x in financial.button if x.label == "Analyze news"][0].click().run()
    assert not financial.exception
    assert any("ABSTAIN" in str(x.value) for x in financial.info)
    assert any("Headline Scenario Results" in x.value for x in financial.markdown)
    print("PASS: news scenario uses explicit abstention and correct labels")

    # A manually supplied external ticker must not be forced into 14 hardcoded names.
    # Re-acquire widgets after each AppTest rerun; conditional widget
    # subtrees and earlier references may be stale.
    company_choices = [
        x for x in financial.selectbox if x.label == "Primary affected company"
    ][0]
    company_choices.set_value("Other ticker (manual entry)")
    financial.run()
    assert not financial.exception
    selected_now = [
        x for x in financial.selectbox if x.label == "Primary affected company"
    ][0]
    assert selected_now.value == "Other ticker (manual entry)", (
        f"Manual ticker selection did not persist: {selected_now.value!r}"
    )
    manual_tickers = [
        x for x in financial.text_input if x.label == "Enter stock ticker"
    ]
    assert len(manual_tickers) == 1, (
        "Expected one manual-ticker field after selecting Other"
    )
    manual_tickers[0].set_value("FUTUREIPO")
    financial.run()
    assert not financial.exception
    [x for x in financial.button if x.label == "Analyze news"][0].click().run()
    assert not financial.exception
    assert metric(financial, "Selected company") == "FUTUREIPO"
    print("PASS: manual ticker scenario does not invent trained model coverage")

    # Manual ticker must work even if the user leaves a normal listed
    # stock selected in the dropdown (no "Other" step required).
    direct = start(PAGES[1])
    [x for x in direct.text_area if x.label == "News text"][0].set_value(
        "Anthropic signs new infrastructure supply deal"
    )
    [x for x in direct.text_input if x.label == "Enter stock ticker"][0].set_value("ANT")
    direct.run()
    [x for x in direct.button if x.label == "Analyze news"][0].click().run()
    assert not direct.exception
    assert metric(direct, "Selected company") == "ANT"
    print("PASS: manual ticker overrides the dropdown without selecting Other")

    ipo = start(PAGES[1])
    inputs = {
        "IPO company": "Example Company",
        "Annual revenue ($), optional": "100000000",
        "Implied equity valuation ($), optional": "1000000000",
    }
    for label, value in inputs.items():
        [x for x in ipo.text_input if x.label == label][0].set_value(value)
    ipo.run()
    [x for x in ipo.button if x.label == "Analyze IPO scenario"][0].click().run()
    assert not ipo.exception
    assert metric(ipo, "Implied price-to-sales multiple") == "10.00×"
    print("PASS: IPO ratio uses provided assumptions")
    assert any(
        x.label == "Fetch recent and historical issuer headlines"
        for x in ipo.button
    )
    assert any(
        x.label == "Fetch observed post-listing stock data"
        for x in ipo.button
    )
    print("PASS: IPO research controls render without network requests")
    [x for x in ipo.text_input if x.label == "Annual revenue ($), optional"][0].set_value("0")
    ipo.run()
    [x for x in ipo.button if x.label == "Analyze IPO scenario"][0].click().run()
    assert not ipo.exception
    assert ipo.error, "Zero revenue should generate a validation error"
    assert not any(x.label == "Implied price-to-sales multiple" for x in ipo.metric)
    print("PASS: invalid IPO inputs cannot display stale valuation")

    start(PAGES[2])
    assistant = start(PAGES[3])
    [x for x in assistant.button if x.label == "Analyze historical evidence"][0].click().run()
    assert not assistant.exception
    assert not assistant.error
    assert len(assistant.metric) >= 3
    print("PASS: historical stock evidence submits safely")

    market = start(PAGES[4])
    assert not market.exception
    assert any(x.label == "Ticker" for x in market.text_input)
    assert any(x.label == "Refresh market evidence" for x in market.button)
    print("PASS: optional current-market page renders without network access")

    print("\nPASS: all portable-demo smoke checks")


if __name__ == "__main__":
    main()
