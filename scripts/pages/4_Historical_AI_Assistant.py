"""Point-in-time research assistant using frozen V7 evidence.

Historical model evidence is real. Narrative generation is
deterministic until a separately tested LLM is integrated.
"""
import json
import re
import sys
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
from local_gemma import ask_local_gemma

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
    "The historical V7 model supplies real frozen ranking evidence. "
    "Optional source-linked headlines can be retrieved from your local "
    "research file. For generated explanations, enable a separately "
    "installed local Gemma model below. No live market quotes or "
    "automated trades are available."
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
    earliest = cutoff - timedelta(days=10)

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

            if not earliest <= stamp < cutoff or ticker not in symbols:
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
                "source_reported_date": str(d.get("source_reported_date", "")),
                "evidence_type": str(d.get("evidence_type", "unverified")),
                "publisher": str(d.get("publisher", "")),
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
    "Research question (used to prioritize matching evidence)",
    value=(
        f"I own {ticker}. What evidence would I review "
        "before deciding whether to hold or sell?"
    ),
    height=100,
    key=f"research_question_{ticker}",
)
st.caption(
    "Choose the stock in the dropdown: typing a different company "
    "in your question does not change the selected model ticker."
)
preview = day.loc[day["ticker"] == ticker, "predicted_1d_log_return"]
if len(preview) == 1:
    st.metric("Historical selected-stock rank score", f"{float(preview.iloc[0]):.3f}")
    st.caption(
        f"Frozen V7 relative ranking for {ticker} on {selected_date}. "
        "It is not a predicted percentage return or a trade instruction."
    )
st.write(
    "Press **Analyze historical evidence** to see the model interpretation "
    "and any previously available, source-linked headlines."
)
use_gemma = st.checkbox(
    "Also generate an explanation using Gemma on this computer (optional)",
    value=False,
    help=(
        "Requires the separate Ollama app running locally with gemma3:1b. "
        "The historical model score and retrieved evidence are not changed."
    ),
)
if use_gemma:
    st.caption(
        "This uses a REAL local language model, not an API key or remote "
        "service. Install Ollama, then run: ollama pull gemma3:1b. "
        "The model may be slow on Intel Macs."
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
    relative_rank = 1 + int(
        (day["predicted_1d_log_return"] > score).sum()
    )
    a.metric("Ensemble ranking score", f"{score:.3f}")
    b.metric("Position among eligible stocks", f"{relative_rank} of {len(day)}")
    c.metric("Evidence split", "2023 test")

    st.caption(
        "This is an ensemble percentile-ranking score, "
        "NOT a predicted percentage return or dollar-price target. "
        "The signal is formed after the selected trading day's close."
    )

    st.markdown("#### What the historical model indicated")

    st.write(
        f"On this historical date, {ticker} ranked "
        f"**{relative_rank} of {len(day)}** eligible stocks by the "
        "V7 ensemble's relative score. A higher position means "
        "the model preferred this stock relative to other candidates "
        "for its short-horizon ranking task. The score does **not** "
        "establish safety, volatility, long-term growth, a probability "
        "of profit, or whether to buy, sell, or hold."
    )

    st.markdown("#### Historical headline evidence (prior 10 days)")
    st.caption(
        "These are source-reported HEADLINES, not verified full articles. "
        "We conservatively exclude same-day headlines to limit look-ahead bias. "
        "A headline's claims or predictions have not been independently checked."
    )

    documents = retrieve_documents(
        DOCS, ticker, selected_date, question
    )

    if documents:
        for i, doc in enumerate(documents, 1):
            with st.expander(f"[{i}] {doc['title']}"):
                st.write(doc["text"])
                st.caption(
                    f"Publisher: {doc['publisher'] or 'Not provided'} | "
                    f"Source-reported date: {doc['source_reported_date'] or 'Not provided'} | "
                    f"Conservative eligibility timestamp: {doc['available_at_utc']}"
                )
                if doc["evidence_type"] == "headline_only":
                    st.caption(
                        "Headline only; this is not a verified full-article summary. "
                        "Source dates/times have not been independently audited."
                    )
                st.markdown(
                    f"[Open original source]({doc['source_url']})"
                )
    else:
        st.warning(
            "No eligible source-linked headlines have been installed "
            "for this stock in the ten days before the selected date. "
            "The news embeddings alone cannot reconstruct articles. "
            "Export the original Perlmutter headlines with "
            "scripts/export_historical_headlines.py to enable retrieval."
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

    if use_gemma:
        st.markdown("#### Locally generated Gemma explanation")
        try:
            with st.spinner("Generating from the selected frozen evidence..."):
                reply = ask_local_gemma(
                    ticker, selected_date, score, question, documents,
                )
            st.write(reply)
            st.caption(
                "Generated by Gemma 3 1B through local Ollama. "
                "The model may hallucinate or misinterpret headlines. "
                "Only the ranking, source dates and displayed headlines "
                "are provided as evidence; this is not a validated trade "
                "forecast. Open each linked source to verify claims."
            )
        except RuntimeError as exc:
            st.warning(
                "Local Gemma is not available. The historical model "
                "evidence above is still valid. " + str(exc)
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
            "Headlines are eligible only when the source-reported "
            "publication day is earlier than the historical signal day. "
            "Source dates are not independently audited; the "
            "conservative end-of-day eligibility timestamp is an "
            "assumption, not a verified article publication time."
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
