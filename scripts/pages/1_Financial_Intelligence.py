"""Streamlit multipage app: scripts/pages is discovered alongside market_replay.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
from datetime import date
from intelligence_engine import COMPANIES, analyze_news, analyze_ipo

st.set_page_config(page_title="Node Zero | Financial Intelligence", layout="wide")
st.title("NODE ZERO — Financial Intelligence")
st.caption("Transparent scenario research • No invented sources • Paper trading only • Not live model inference")
news, ipo = st.tabs(["News and company impact", "IPO research screen"])
with news:
    st.subheader("Analyze a financial headline")
    st.write("Paste a dated headline and choose its primary company. This initial panel uses transparent rules, **not yet FinBERT or learned stock-impact predictions**.")
    headline = st.text_area("News text", placeholder="Example: NVIDIA raises guidance following strong AI accelerator demand", height=110)
    left, middle, right = st.columns(3)
    ticker = left.selectbox("Primary affected company", sorted(COMPANIES))
    published = middle.date_input("News publication date", value=date.today())
    cutoff = right.date_input("Analysis cutoff (no future news)", value=date.today())
    st.caption("Optional: enter a validated numerical model prediction only if it truly comes from the same cutoff. Leave blank for news-only analysis.")
    forecast_str = st.text_input("Model's 1-day predicted return, decimal (optional)", placeholder="Example: 0.012 for +1.2% — do not invent this")
    if st.button("Analyze news", type="primary"):
        try:
            forecast = float(forecast_str) if forecast_str.strip() else None
            result = analyze_news(headline, ticker, published.isoformat(), forecast, cutoff.isoformat())
            st.session_state["nz_news_result"] = result
        except (ValueError, TypeError) as e:
            st.error(str(e))
    result = st.session_state.get("nz_news_result")
    if result:
        st.markdown("### Evidence-based decision explanation")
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
    st.subheader("Research a proposed IPO")
    st.write("Enter documented offering data. This panel does not fabricate share prices or recommend trading an unlisted stock.")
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
        st.markdown("### IPO assessment")
        st.info(result["assessment"])
        if result["price_to_sales"] is not None:
            st.metric("Implied price-to-sales multiple", f"{result['price_to_sales']:.2f}×")
        if result["information_gaps"]:
            st.write("**Missing inputs:**", "; ".join(result["information_gaps"]))
        st.write("**What this signifies:**", result["reason"])
        st.write("**Evidence provenance:**", result["evidence"])
        st.download_button("Export IPO assessment as JSON", __import__('json').dumps(result, indent=2), file_name="nodezero_ipo_assessment.json", mime="application/json")


# NODEZERO_CONTRAST_FIX_V1
st.markdown("""
<style>
/* Light, readable cards for financial and GPU metrics. */
.stApp div[data-testid="stMetric"] {
    background: #F4F7FB !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 14px !important;
    padding: 18px !important;
    box-shadow: 0 2px 5px rgba(20, 40, 70, 0.04);
}
.stApp div[data-testid="stMetric"] [data-testid="stMetricValue"],
.stApp div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: #132B46 !important;
    opacity: 1 !important;
}
.stApp div[data-testid="stMetric"] [data-testid="stMetricLabel"],
.stApp div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: #475569 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)



# NODEZERO_READABLE_METRICS
st.markdown("""
<style>
div[data-testid="stMetric"] {
    background: #F1F5FA !important;
    border: 1px solid #D8E2EE !important;
    border-radius: 12px !important;
    padding: 18px !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: #152B46 !important;
    opacity: 1 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: #475569 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)
