"""Dated current-market and IPO research, separate from V7 forecasts."""

import json
import sys
from pathlib import Path
import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from ui_style import apply_theme

ROOT = Path(__file__).resolve().parents[2]

apply_theme()
st.title("2026 Market Snapshot & IPO Research")

st.info(
    "Dated 2026 market research, separate from the frozen "
    "V7 historical model. No live price feed or V7 "
    "forecast is available for newly listed stocks."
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

st.subheader("Documented 2026 IPO Listings")
st.dataframe(companies, hide_index=True, use_container_width=True)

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
    "[SpaceX June 2026 SEC quarterly filing]"
    "(https://www.sec.gov/Archives/edgar/data/1181412/"
    "000162828026052535/spcx-20260630.htm)"
)

st.markdown("#### Saved market snapshot · Not a live quote")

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
            use_container_width=True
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
