"""Dated current-market and IPO research, separate from V7 forecasts."""

import json
from pathlib import Path
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]

st.title("2026 Market & IPO Research")

st.info(
    "Current-market research is separate from the frozen V7 "
    "historical forecasting model. These companies have not "
    "been validated for V7 predictions."
)

companies = pd.DataFrame([
    {
        "Company": "Anthropic",
        "Ticker": "ANT",
        "First trading date": "2026-11-19",
        "IPO offer price": "$83.00",
        "V7 forecast supported": "No",
    },
    {
        "Company": "SpaceX",
        "Ticker": "SPCX",
        "First trading date": "2026-06-12",
        "IPO offer price": "$135.00",
        "V7 forecast supported": "No",
    },
])

st.subheader("Recent public listings")
st.dataframe(companies, hide_index=True, width="stretch")

st.caption(
    "IPO offer prices are historical offering prices, "
    "not current market quotes."
)

st.markdown("#### Official sources")

st.markdown(
    "[Anthropic IPO — Nasdaq]"
    "(https://www.nasdaq.com/newsroom/anthropic-marks-ipo-at-nasdaq)"
)

st.markdown(
    "[SpaceX SEC filing]"
    "(https://www.sec.gov/Archives/edgar/data/1181412/"
    "000162828026052535/spcx-20260630.htm)"
)

st.markdown("#### Saved market snapshot")

snapshot = ROOT / "demo_data/market_snapshot_2026.json"

if snapshot.exists():
    data = json.loads(snapshot.read_text())
    st.caption(
        "Provider: " + data["provider"]
        + " | Retrieved UTC: " + data["retrieved_at_utc"]
    )
    if data["quotes"]:
        st.dataframe(
            pd.DataFrame(data["quotes"]),
            hide_index=True,
            width="stretch"
        )
    else:
        st.warning("The snapshot contains no available quotes.")
else:
    st.warning(
        "No market-data snapshot has been captured yet. "
        "No prices are being estimated or fabricated."
    )

st.markdown("#### Why no automated prediction?")

st.write(
    "V7 was trained on its original historical stock universe "
    "using data through 2021. Recently listed stocks require "
    "new historical data, compatible feature preparation, "
    "model evaluation, and potentially retraining."
)

st.write(
    "The IPO research forms elsewhere in Node Zero use "
    "supplied financial assumptions and rule-based analysis. "
    "They are not model-generated return forecasts."
)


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
