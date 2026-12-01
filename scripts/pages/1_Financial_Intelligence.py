"""Streamlit multipage app: scripts/pages is discovered alongside market_replay.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
from datetime import date
from intelligence_engine import COMPANIES, analyze_news, analyze_ipo
from ui_style import apply_theme

st.set_page_config(page_title="Node Zero | Financial Intelligence", layout="wide")
apply_theme()
st.title("Financial Intelligence")
st.caption("Headline and IPO scenarios · User-provided inputs · No live model forecasts")
news, ipo = st.tabs(["Headline Scenarios", "IPO Valuation Scenarios"])
with news:
    st.subheader("Headline Scenario Analysis")
    st.write("Enter a headline and select its company. This page detects predefined wording and possible economic relationships; it **does not** verify the source, run FinBERT, or forecast stock returns.")
    headline = st.text_area("News text", placeholder="Example: NVIDIA raises guidance following strong AI accelerator demand", height=110)
    left, middle, right = st.columns(3)
    ticker = left.selectbox("Primary affected company", sorted(COMPANIES))
    published = middle.date_input("News publication date", value=date.today())
    cutoff = right.date_input("Analysis cutoff (no future news)", value=date.today())
    st.caption("Optional numerical input is a user-provided scenario assumption only; Node Zero does not generate or validate it. Leave blank for wording analysis.")
    forecast_str = st.text_input("Hypothetical 1-day return assumption (decimal, optional)", placeholder="Example: 0.012 for +1.2% — do not invent this")
    if st.button("Analyze news", type="primary"):
        try:
            forecast = float(forecast_str) if forecast_str.strip() else None
            result = analyze_news(headline, ticker, published.isoformat(), forecast, cutoff.isoformat())
            st.session_state["nz_news_result"] = result
        except (ValueError, TypeError) as e:
            st.error(str(e))
    result = st.session_state.get("nz_news_result")
    if result:
        st.markdown("### Headline Scenario Results")
        st.info(result["paper_signal"])
        a,b,c=st.columns(3)
        a.metric("Company", result["company"])
        b.metric("Industry", result["industry"])
        c.metric("Headline wording", result["text_sentiment"])
        st.write("**Detected wording:**", ", ".join(result["matched_positive_terms"] + result["matched_negative_terms"]) or "No recognized polarity terms")
        st.write("**Possible affected companies and transmission channels:**")
        st.dataframe(pd.DataFrame(result["affected"]), hide_index=True, width="stretch")
        st.write("**Why the signal is limited:**", result["reason"])
        st.write("**Evidence provenance:**", result["evidence"])
        st.caption(f"Headline published {result['published_at']} • analysis cutoff {result['cutoff']}")
        st.download_button("Export explanation as JSON", __import__('json').dumps(result, indent=2), file_name="nodezero_news_analysis.json", mime="application/json")
with ipo:
    st.subheader("IPO Valuation Scenario")
    st.write("Enter hypothetical or independently documented offering figures. The page calculates a valuation multiple and identifies information gaps; it does not retrieve filings or establish a fair price.")
    company = st.text_input("IPO company", placeholder="Name from a filing")
    industry = st.selectbox("Industry", ["AI / software", "Semiconductors", "Consumer", "Healthcare", "Financial services", "Other"])
    price_str = st.text_input("Offer price per share ($), optional")
    revenue_str = st.text_input("Annual revenue ($), optional")
    val_str = st.text_input("Implied equity valuation ($), optional")
    growth_str = st.text_input("Revenue growth (%), optional")
    if st.button("Analyze IPO scenario", type="primary"):
        def opt(s): return float(s.replace(",", "")) if s.strip() else None
        try:
            result = analyze_ipo(company,industry,opt(price_str),opt(revenue_str),opt(val_str),opt(growth_str))
            st.session_state["nz_ipo_result"] = result
        except ValueError as e:
            st.error(str(e))
    result = st.session_state.get("nz_ipo_result")
    if result:
        st.markdown("### IPO Scenario Results")
        st.info(result["assessment"])
        if result["price_to_sales"] is not None:
            st.metric("Implied price-to-sales multiple", f"{result['price_to_sales']:.2f}×")
        if result["information_gaps"]:
            st.write("**Missing inputs:**", "; ".join(result["information_gaps"]))
        st.write("**What this signifies:**", result["reason"])
        st.write("**Evidence provenance:**", result["evidence"])
        st.download_button("Export IPO assessment as JSON", __import__('json').dumps(result, indent=2), file_name="nodezero_ipo_assessment.json", mime="application/json")
