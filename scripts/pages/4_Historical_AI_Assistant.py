"""Point-in-time research assistant using frozen V7 evidence.

Historical model evidence is real. Narrative generation is
deterministic until a separately tested LLM is integrated.
"""
import json
import re
from datetime import datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
RANKS = ROOT / "demo_data/v7_frozen_2023/ensemble_rank.csv"
DOCS = ROOT / "demo_data/research_documents.jsonl"

st.set_page_config(
    page_title="Node Zero | AI Research",
    page_icon="🔎",
    layout="wide",
)

st.title("AI Research Assistant")
st.caption("Historical intelligence · Frozen V7 · Point-in-time evidence")

st.info(
    "This version retrieves real historical model results and "
    "optional dated documents. It does not yet run Gemma. "
    "It is not a live market feed or an automated trading advisor."
)

@st.cache_data
def load_ranks(path):
    df = pd.read_csv(path)
    required = {
        "asof_date",
        "ticker",
        "predicted_1d_log_return",
    }
    if not required.issubset(df.columns):
        raise ValueError("Historical rank dataset has missing columns.")
    df["asof_date"] = df["asof_date"].astype(str)
    df["ticker"] = df["ticker"].astype(str).str.upper()
    return df

def retrieve_documents(path, ticker, asof_day, question):
    if not path.exists():
        return []

    # Conservative point-in-time rule:
    # Documents must have been available BEFORE the selected
    # trading date begins in New York.
    cutoff = datetime.combine(
        pd.Timestamp(asof_day).date(),
        time.min,
        tzinfo=ZoneInfo("America/New_York"),
    ).astimezone(timezone.utc)

    words = set(re.findall(r"[a-z]{4,}", question.lower()))
    stop = {
        "should", "would", "could", "there", "their",
        "about", "stock", "shares", "what", "have",
        "with", "keep", "sell", "hold", "based",
    }
    words -= stop

    matches = []

    for line in path.read_text().splitlines():
        if not line.strip():
            continue

        try:
            d = json.loads(line)
            stamp = datetime.fromisoformat(
                d["available_at_utc"].replace("Z", "+00:00")
            )
            if stamp.tzinfo is None:
                continue
            stamp = stamp.astimezone(timezone.utc)

            symbols = d.get("tickers", [d.get("ticker", "")])
            if isinstance(symbols, str):
                symbols = [symbols]

            symbols = {str(s).upper() for s in symbols}

            if stamp >= cutoff or ticker not in symbols:
                continue

            title = str(d.get("title", "Untitled document"))
            body = str(d.get("text", "")).strip()
            url = str(d.get("source_url", "")).strip()

            # No document text, no evidence.
            if not body or not url.startswith("https://"):
                continue

            text = (title + " " + body).lower()
            relevance = sum(word in text for word in words)

            matches.append((relevance, stamp, {
                "title": title,
                "text": body[:1600],
                "source_url": url,
                "available_at_utc": stamp.isoformat(),
            }))

        except (ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue

    matches.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [entry[2] for entry in matches[:3]]

if not RANKS.exists():
    st.error("Frozen historical results are missing.")
    st.stop()

df = load_ranks(str(RANKS))
dates = sorted(df["asof_date"].unique(), reverse=True)

left, right = st.columns([1, 1])

with left:
    selected_date = st.selectbox(
        "Historical trading date",
        dates,
        index=0,
    )

day = df[df["asof_date"] == selected_date]

with right:
    ticker = st.selectbox(
        "Stock",
        sorted(day["ticker"].unique()),
        index=0,
    )

question = st.text_area(
    "Ask a research question",
    value=(
        f"I own {ticker}. What evidence would I review "
        "before deciding whether to hold or sell?"
    ),
    height=100,
)

if st.button("Analyze historical evidence", type="primary"):
    matched = day[day["ticker"] == ticker]

    if matched.empty:
        st.error("No historical model evidence for this stock and date.")
        st.stop()

    score = float(matched.iloc[0]["predicted_1d_log_return"])

    if not 0 <= score <= 1:
        st.error("Unexpected ranking score; cannot interpret safely.")
        st.stop()

    st.divider()
    st.subheader(f"{ticker} — {selected_date}")

    a, b, c = st.columns(3)
    a.metric("Ensemble ranking score", f"{score:.3f}")
    b.metric("Eligible stocks", f"{len(day)}")
    c.metric("Evidence split", "2023 test")

    st.caption(
        "This is an ensemble percentile-ranking score, "
        "NOT a predicted percentage return or dollar-price target. "
        "The signal is formed after the selected trading day's close."
    )

    st.markdown("#### What the historical model indicated")

    if score >= 0.75:
        st.write(
            "The stock received a relatively high ranking "
            "among eligible stocks on this date. "
            "This is a relative model signal, not a buy recommendation."
        )
    elif score <= 0.25:
        st.write(
            "The stock received a relatively low ranking "
            "among eligible stocks on this date. "
            "This is not sufficient evidence to recommend selling."
        )
    else:
        st.write(
            "The stock ranked in the middle portion of the "
            "eligible universe. The ranking does not establish "
            "a clear trading decision."
        )

    st.markdown("#### Documents available before this date")

    documents = retrieve_documents(
        DOCS, ticker, selected_date, question
    )

    if documents:
        for i, doc in enumerate(documents, 1):
            with st.expander(f"[{i}] {doc['title']}"):
                st.write(doc["text"])
                st.caption(
                    f"Available: {doc['available_at_utc']}"
                )
                st.markdown(
                    f"[Open original source]({doc['source_url']})"
                )
    else:
        st.warning(
            "No independently sourced, date-verified article "
            "text is available for this stock and date. "
            "The existing FinBERT embeddings cannot be "
            "converted back into the original news articles."
        )

    st.markdown("#### Research assessment")

    st.write(
        "Before making a hold-or-sell decision, review "
        "the company's financial position, valuation, "
        "news available at the decision time, risk exposure, "
        "investment horizon, and portfolio concentration."
    )

    st.info(
        "ABSTAIN — The historical ranking alone cannot justify "
        "a personalized buy, hold, or sell instruction. "
        "This page does not use subsequent outcomes "
        "to explain the historical decision."
    )

    with st.expander("Evidence and methodology"):
        st.write(
            "Source: demo_data/v7_frozen_2023/ensemble_rank.csv"
        )
        st.write(
            "Six V7 checkpoints, daily equal-weight "
            "percentile-rank ensemble."
        )
        st.write(
            "Documents are eligible only if a verifiable "
            "availability timestamp predates the selected day. "
            "This conservative policy excludes same-day news."
        )

    with st.expander("Other high-ranking stocks that day"):
        top = day.sort_values(
            "predicted_1d_log_return",
            ascending=False
        ).head(10).copy()

        top = top.rename(columns={
            "predicted_1d_log_return": "Ensemble rank score"
        })

        st.dataframe(
            top[["ticker", "Ensemble rank score"]],
            hide_index=True,
            width="stretch",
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
