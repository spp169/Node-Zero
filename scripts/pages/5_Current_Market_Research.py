"""Optional internet-connected, source-linked market research for local Mac demos."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from current_market_data import fetch_market_research, validate_ticker
from local_gemma import ask_local_market_research
from ui_style import apply_theme

st.set_page_config(
    page_title="Node Zero | Current Market Research",
    page_icon="📈",
    layout="wide",
)
apply_theme()
st.title("Current Market Research")
st.caption(
    "On-demand Yahoo Finance data · Dated adjusted closes · "
    "Source-linked recent headlines · Optional local Gemma"
)
st.info(
    "This is an internet-connected **research panel**, separate from the "
    "2010–2023 V7 training and evaluation. It does not retrain V7, "
    "produce a calibrated future price forecast, or trade shares. "
    "Yahoo data and headlines may be delayed, incomplete or unavailable."
)

a, b = st.columns([2, 1])
with a:
    symbol_input = st.text_input(
        "Ticker", value="NVDA",
        help="Use a valid listed stock symbol, e.g. AAPL, NVDA, MSFT or SPY.",
    )
with b:
    st.caption("No private API key is needed for Yahoo via yfinance.")
    fetch_clicked = st.button("Refresh market evidence", type="primary")

if fetch_clicked:
    st.session_state.pop("nz_current_snapshot", None)
    try:
        symbol = validate_ticker(symbol_input)
        with st.spinner("Downloading latest available price observations and headlines..."):
            snapshot = fetch_market_research(symbol)
        st.session_state["nz_current_snapshot"] = snapshot
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))

snapshot = st.session_state.get("nz_current_snapshot")
if snapshot and snapshot["ticker"] != symbol_input.strip().upper():
    snapshot = None

def fmt_pct(value):
    return f"{value:+.2f}%" if value is not None else "N/A"

if snapshot:
    stock = snapshot["stock"]
    spy = snapshot.get("spy")
    qqq = snapshot.get("qqq")

    st.divider()
    st.subheader(f"{snapshot['ticker']} · Observed market performance")
    st.caption(
        f"Retrieved (UTC): {snapshot['retrieved_at_utc']} · "
        f"Latest available stock daily bar: {stock['bar_date']} · "
        f"Provider: {snapshot['data_source']}"
    )
    st.warning(
        "Daily adjusted closes are NOT live executable quotations, and "
        "the latest session may still be incomplete. Recent movements "
        "do not establish what the stock will do next."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest adjusted close (USD)", f"${stock['last_adjusted_close']:,.2f}")
    c2.metric("Last 5 sessions", fmt_pct(stock["observed_5_session_change_pct"]))
    c3.metric("Last 20 sessions", fmt_pct(stock["observed_20_session_change_pct"]))
    c4.metric(
        "20-session volatility (annualized)",
        fmt_pct(stock["observed_20_session_annualized_volatility_pct"]),
    )

    st.caption("N/A indicates insufficient trading history for the selected calculation.")

    st.markdown("#### Observed price change vs SPY")
    st.caption(
        "Both series start at 100 over their overlapping observations. "
        "This is descriptive historical performance, not a future-return prediction."
    )
    chart_stock = pd.DataFrame(stock["chart"]).rename(
        columns={"adjusted_close": snapshot["ticker"]}
    )
    if spy:
        chart_spy = pd.DataFrame(spy["chart"]).rename(
            columns={"adjusted_close": "SPY"}
        )
        chart = chart_stock.merge(chart_spy, on="date", how="inner")
        if qqq and snapshot["ticker"] not in {"SPY", "QQQ"}:
            chart_qqq = pd.DataFrame(qqq["chart"]).rename(
                columns={"adjusted_close": "QQQ"}
            )
            chart = chart.merge(chart_qqq, on="date", how="inner")
        if len(chart) > 1:
            for key in [key for key in chart.columns if key != "date"]:
                chart[key] = 100.0 * chart[key] / chart[key].iloc[0]
            st.line_chart(chart.set_index("date"))
        else:
            st.info("Not enough overlapping stock and SPY sessions for comparison.")
        d1, d2 = st.columns(2)
        d1.metric("SPY · 20-session movement", fmt_pct(
            spy["observed_20_session_change_pct"]
        ))
        stock_20 = stock["observed_20_session_change_pct"]
        spy_20 = spy["observed_20_session_change_pct"]
        difference = stock_20 - spy_20 if stock_20 is not None and spy_20 is not None else None
        d2.metric("Relative 20-session performance vs SPY", fmt_pct(difference))
        if qqq:
            st.metric(
                "QQQ · 20-session tech/Nasdaq-100 proxy",
                fmt_pct(qqq["observed_20_session_change_pct"]),
            )
        elif snapshot.get("qqq_error"):
            st.caption(snapshot["qqq_error"])
    else:
        st.info(snapshot.get("benchmark_error") or "SPY data unavailable.")

    st.markdown("#### Recent dated company headlines")
    news = snapshot.get("news", [])
    if news:
        for index, article in enumerate(news, 1):
            with st.expander(f"[N{index}] {article['title']}"):
                st.caption(
                    f"{article['publisher']} · Published UTC: "
                    f"{article['published_at_utc']} · Headline only"
                )
                st.link_button("Open source / news aggregator", article["url"])
        st.caption(
            "The headlines have not been independently verified. "
            "Their publication timestamps are provider-reported. "
            "No full article content was retrieved."
        )
    else:
        st.warning(
            snapshot.get("news_error") or
            "No dated news evidence returned by the provider."
        )

    st.markdown("#### Optional business-event hypothesis")
    hypothetical_event = st.text_area(
        "Unverified / hypothetical event to discuss (optional)",
        value="",
        placeholder=(
            "Example: A major AI customer shifts some NVIDIA GPU "
            "purchases to Google TPUs"
        ),
        height=75,
    )
    st.caption(
        "Your entered event is treated as an UNVERIFIED hypothesis, "
        "not as an article, sourced market development or prediction."
    )

    st.markdown("#### Ask the local AI to synthesize the evidence")
    question = st.text_area(
        "Research question",
        value=(
            f"What does the observed market performance and the dated "
            f"news suggest about possible positive and negative scenarios "
            f"for {snapshot['ticker']}? What evidence is still missing?"
        ),
        height=95,
    )
    st.caption(
        "Local Ollama/Gemma is optional. Its answer must distinguish "
        "observed facts from hypotheses and cannot verify article bodies "
        "or issue personalized trading instructions."
    )

    if st.button("Generate evidence-grounded analysis"):
        try:
            with st.spinner("Gemma is analyzing the downloaded evidence..."):
                evidence = dict(snapshot)
                if hypothetical_event.strip():
                    evidence["user_hypothetical_headline"] = hypothetical_event.strip()
                response = ask_local_market_research(question, evidence)
            st.markdown("#### Experimental Gemma research interpretation")
            st.write(response)
            st.caption(
                "Generated text can hallucinate. Cross-check all claims "
                "against the timestamps, metrics and linked headlines above. "
                "The historical V7 model did not produce this answer."
            )
        except RuntimeError as exc:
            st.error(str(exc))

    with st.expander("Research methodology and limitations"):
        st.write(
            "Prices are daily adjusted closes downloaded with yfinance, "
            "not broker quotes. Five- and twenty-session performance are "
            "backward-looking percentage changes. Volatility estimates "
            "are based on recent daily returns. The optional Yahoo Finance "
            "news feed is fallible; missing headlines are not evidence "
            "that nothing happened. No current FinBERT prediction, "
            "price-target calibration, automatic trades, or investment "
            "recommendations are performed."
        )
else:
    st.caption(
        "Enter a ticker and press **Refresh market evidence**. "
        "The page makes no external requests until you explicitly refresh."
    )
