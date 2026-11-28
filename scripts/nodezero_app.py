"""Node Zero unified historical research application.

Run with:
    streamlit run scripts/nodezero_app.py

Historical research only. No live orders or current model forecasts.
"""
import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "runs/portfolio_test/v7_frozen_2023"

st.set_page_config(
    page_title="Node Zero | Financial AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {max-width:1350px;padding-top:2rem}
h1,h2,h3 {letter-spacing:-0.035em}
[data-testid="stMetric"] {
    background:#17263b;
    border:1px solid #33445c;
    border-radius:12px;
    padding:14px;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("NODE ZERO")
    st.caption("Distributed Financial Intelligence")
    st.divider()
    st.success("V7 historical research available")
    st.caption("Use the sidebar pages to open Financial Intelligence.")
    st.divider()
    st.caption("Research prototype • No live trading")

st.title("Node Zero")
st.caption(
    "Multimodal Transformer ensemble | Distributed AI | "
    "Historical portfolio research"
)

st.warning(
    "Historical simulation only. The 2023 held-out strategy "
    "underperformed the market. Stock ranking scores are not "
    "calibrated future-return forecasts."
)

tabs = st.tabs([
    "Portfolio Simulator",
    "Historical Stock Research",
    "Distributed AI",
    "Project Overview",
])

summary_path = TEST / "ensemble_top20/summary.json"
equity_path = TEST / "ensemble_top20/equity_curves.csv"
trades_path = TEST / "ensemble_top20/daily_trades.csv"
ranks_path = TEST / "ensemble_rank.csv"

@st.cache_data
def load_data():
    summary = json.loads(summary_path.read_text())
    equity = pd.read_csv(equity_path)
    trades = pd.read_csv(trades_path)
    ranks = pd.read_csv(ranks_path)
    return summary, equity, trades, ranks

if not all(p.exists() for p in [
    summary_path, equity_path, trades_path, ranks_path
]):
    st.error(
        "Missing V7 historical files. This application must be "
        "run from the repository with its saved research outputs."
    )
    st.stop()

summary, equity, trades, ranks = load_data()
equity = equity.sort_values("asof_date").reset_index(drop=True)
dates = equity["asof_date"].tolist()

with tabs[0]:
    st.subheader("2023 Held-Out Portfolio Simulation")

    a, b, c, d = st.columns(4)
    for col, name in zip(
        [a, b, c, d],
        ["Top20", "SPY", "EqualEligible", "QQQ"]
    ):
        result = summary["results"][name]
        col.metric(
            f"{name} total return",
            f"{result['total_return']*100:+.2f}%",
        )

    chart = equity.set_index("asof_date")[
        ["Top20", "SPY", "QQQ", "VTI", "VOO", "EqualEligible"]
    ]
    st.line_chart(chart, height=420)
    st.caption(
        "Indexed portfolio growth. Each date's observation includes "
        "the subsequently realized trading cycle."
    )

    selected = st.select_slider(
        "Historical signal date",
        options=dates,
        value=dates[-1],
        key="portfolio_day",
    )

    row = equity.loc[equity["asof_date"] == selected].iloc[0]
    trade = trades.loc[
        (trades["strategy"] == "Top20") &
        (trades["asof_date"] == selected)
    ].iloc[0]

    a, b, c, d = st.columns(4)
    a.metric("Portfolio growth", f"{row['Top20']:.4f}×")
    b.metric("SPY growth", f"{row['SPY']:.4f}×")
    c.metric("Trading-cycle net return", f"{trade['net_return']*100:+.2f}%")
    d.metric("Gross weight turnover", f"{trade['turnover']*100:.2f}%")

    st.caption(
        "Turnover sums absolute portfolio-weight changes. "
        "The final day additionally includes closing liquidation."
    )

    st.markdown("#### Portfolio selections")

    day_ranks = ranks.loc[
        ranks["asof_date"] == selected
    ].copy()

    selected_tickers = set(str(trade["tickers"]).split("|"))
    chosen = day_ranks[
        day_ranks["ticker"].isin(selected_tickers)
    ].sort_values(
        "predicted_1d_log_return", ascending=False
    ).head(20)

    chosen = chosen.rename(columns={
        "ticker": "Ticker",
        "predicted_1d_log_return": "Ensemble percentile-rank score",
    })
    st.dataframe(
        chosen[["Ticker", "Ensemble percentile-rank score"]],
        hide_index=True,
        use_container_width=True,
    )

    st.write(
        f"**Signal:** {trade['asof_date']} | "
        f"**Entry:** {trade['entry_open']} | "
        f"**Exit:** {trade['exit_open']}"
    )
    st.caption(
        "The rank score is used for ordering stocks; "
        "it does not represent a predicted percentage return."
    )

with tabs[1]:
    st.subheader("Historical Stock Research")
    ticker = st.selectbox(
        "Select a stock",
        sorted(ranks["ticker"].unique()),
    )

    history = ranks.loc[
        ranks["ticker"] == ticker,
        ["asof_date", "predicted_1d_log_return"]
    ].sort_values("asof_date")

    st.metric("Available historical observations", len(history))
    st.line_chart(
        history.set_index("asof_date")[
            "predicted_1d_log_return"
        ],
        height=350,
    )
    st.caption(
        "Historical ensemble percentile-rank scores, not "
        "stock prices or numerical forecasts. "
        "News and IPO scenario research are available through "
        "the separate Financial Intelligence sidebar page."
    )

with tabs[2]:
    st.subheader("Distributed AI Performance")

    a, b, c = st.columns(3)
    a.metric("Model layers", "12")
    b.metric("Maximum GPUs benchmarked", "16")
    c.metric("4 → 16 GPU speedup", "3.893×")

    scaling_path = (
        ROOT / "results/v7_scaling/large_scaling_summary.csv"
    )
    if scaling_path.exists():
        st.markdown("#### Scaling measurements")
        st.dataframe(
            pd.read_csv(scaling_path),
            hide_index=True,
            use_container_width=True,
        )

    st.info(
        "Measured scaling efficiency was 97.3% from 4 to 16 GPUs. "
        "The experiment used a fixed per-GPU batch size; "
        "it is not strict fixed-global-batch strong scaling."
    )

    st.markdown("#### Communication profiling")
    st.write(
        "Accumulated rank-0 NCCL all-reduce CUDA activity "
        "increased from 472.628 ms (4 GPUs) to approximately "
        "1,270 ms (16 GPUs) over four recorded steps."
    )
    st.caption(
        "These are summed CUDA activity durations, not "
        "exclusive percentages of training wall time."
    )

with tabs[3]:
    st.subheader("About Node Zero")
    st.write(
        "Node Zero is a distributed deep-learning research "
        "project combining historical stock-market features, "
        "FinBERT news embeddings, Transformer forecasting, "
        "portfolio simulation, and GPU performance evaluation."
    )

    st.markdown("#### Evaluation")
    st.write(
        "The six-model ensemble returned -12.52% during the "
        "2022 validation period, but returned -17.77% in the "
        "frozen 2023 held-out evaluation versus SPY's +25.35%."
    )

    st.markdown("#### Research limitations")
    st.write(
        "The historical stock universe has survivorship bias; "
        "news timestamps have availability limitations; "
        "the relationship graph is not integrated into V7; "
        "and historical performance does not establish "
        "predictive profitability."
    )
