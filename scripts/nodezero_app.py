"""Node Zero unified historical research application.

Run with:
    streamlit run scripts/nodezero_app.py

Historical research only. No live orders or current model forecasts.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Streamlit and AppTest can execute this file without the repository root
# on sys.path. Import the sibling helper using its absolute script directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from portfolio_replay import build_account_replay


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "runs/portfolio_test/v7_frozen_2023"
if not TEST.exists():
    TEST = ROOT / "demo_data/v7_frozen_2023"

st.set_page_config(
    page_title="Node Zero | Financial AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container {max-width:1350px;padding-top:1.8rem}
h1,h2,h3 {letter-spacing:-0.025em}
.stApp div[data-testid="stMetric"] {
    background: #F4F7FB !important;
    border: 1px solid #DCE5F0 !important;
    border-radius: 14px;
    padding: 16px;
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

    st.markdown("#### Hypothetical account balance")
    starting_capital = st.number_input(
        "Starting capital ($)",
        min_value=1000.0,
        max_value=10000000.0,
        value=10000.0,
        step=1000.0,
        format="%.2f",
        help="Scales the same frozen 2023 historical strategy, without changing its trades.",
    )
    replay = build_account_replay(equity, starting_capital)

    chart = replay.assign(
        trading_date=pd.to_datetime(replay["asof_date"])
    ).set_index("trading_date").rename(columns={
        "account_value_usd": "Node Zero Top20 ($)",
        "benchmark_value_usd": "SPY benchmark ($)",
    })
    st.line_chart(
        chart[["Node Zero Top20 ($)", "SPY benchmark ($)"]],
        height=385,
    )
    st.caption(
        "Dollar values are the recorded historical equity multipliers scaled "
        "by the hypothetical starting capital. Each plotted date reflects "
        "the subsequent open-to-open trading cycle—not a value known "
        "when the signal was generated. No live account is connected."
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

    replay_row = replay.loc[replay["asof_date"] == selected].iloc[0]
    account_value = float(replay_row["account_value_usd"])
    benchmark_value = float(replay_row["benchmark_value_usd"])
    cumulative_pl = float(replay_row["cumulative_pnl_usd"])
    cycle_pl = float(replay_row["period_pnl_usd"])

    a, b, c, d = st.columns(4)
    a.metric("Simulated account value", f"${account_value:,.2f}")
    b.metric("Cumulative P/L", f"${cumulative_pl:+,.2f}")
    c.metric("Trading-cycle P/L", f"${cycle_pl:+,.2f}")
    d.metric("SPY comparison", f"${benchmark_value:,.2f}")

    a, b, c = st.columns(3)
    a.metric("Portfolio growth factor", f"{row['Top20']:.4f}×")
    b.metric("Trading-cycle net return", f"{trade['net_return']*100:+.2f}%")
    c.metric("Weight turnover", f"{trade['turnover']*100:.2f}%")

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
        width='stretch',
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

    with st.expander("Historical trading cycles and costs"):
        st.write(
            "This is a research backtest, not a brokerage ledger. "
            "The source file records which stocks were selected and the "
            "portfolio-level return, turnover, and fee fraction for each "
            "cycle. It does not include share quantities, exact dollar "
            "allocations per stock, deposits, or withdrawals."
        )
        cycle_history = trades.loc[
            trades["strategy"] == "Top20",
            ["asof_date", "entry_open", "exit_open", "number_holdings",
             "net_return", "turnover", "fee_fraction"],
        ].copy()
        cycle_history["Net return (%)"] = cycle_history["net_return"] * 100
        cycle_history["Turnover (%)"] = cycle_history["turnover"] * 100
        cycle_history["Recorded fee fraction (%)"] = (
            cycle_history["fee_fraction"] * 100
        )
        st.dataframe(
            cycle_history[[
                "asof_date", "entry_open", "exit_open", "number_holdings",
                "Net return (%)", "Turnover (%)",
                "Recorded fee fraction (%)",
            ]].tail(20),
            hide_index=True, width="stretch",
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
        history.assign(asof_date=pd.to_datetime(history["asof_date"]))
        .set_index("asof_date")["predicted_1d_log_return"],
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
            width='stretch',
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


    st.divider()
    st.markdown("#### Distributed inference scaling")

    inference_path = (
        ROOT / "results/v7_scaling/inference_scaling_summary.csv"
    )

    if inference_path.exists():
        inference = pd.read_csv(inference_path)

        a, b, c = st.columns(3)
        final = inference.loc[inference["gpus"] == 16].iloc[0]

        a.metric(
            "16-GPU throughput",
            f"{final['requests_per_second']:.2f} req/s"
        )
        b.metric(
            "Inference speedup",
            f"{final['speedup']:.3f}×"
        )
        c.metric(
            "Parallel efficiency",
            f"{final['efficiency_pct']:.1f}%"
        )

        st.bar_chart(
            inference.set_index("gpus")[["requests_per_second"]]
        )

        with st.expander("Detailed inference measurements"):
            st.dataframe(
                inference,
                hide_index=True,
                width="stretch"
            )

    st.caption(
        "Fixed 720-request historical workload, using one "
        "replicated checkpoint. Results exclude checkpoint loading "
        "and data preparation; they do not measure full ensemble "
        "serving performance."
    )

    st.divider()
    st.markdown("#### FinBERT news ablation")

    ablation_path = (
        ROOT / "results/v7_scaling/news_ablation_comparison.csv"
    )

    if ablation_path.exists():
        ablation = pd.read_csv(ablation_path)

        price_ic = ablation["price_only_best_val_ic"].mean()
        news_ic = ablation["news_best_val_ic"].mean()

        a, b, c = st.columns(3)
        a.metric("Price-only validation IC", f"{price_ic:+.6f}")
        b.metric("Price + news validation IC", f"{news_ic:+.6f}")
        c.metric("News IC difference", f"{news_ic-price_ic:+.6f}")

        st.bar_chart(
            ablation.set_index("seed")[
                ["price_only_best_val_ic", "news_best_val_ic"]
            ]
        )

        with st.expander("Six-seed comparison"):
            st.dataframe(
                ablation,
                hide_index=True,
                width="stretch"
            )

    st.info(
        "FinBERT news improved validation IC in 3 of 6 seeds, "
        "with a negligible average improvement. These are "
        "checkpoint-selected 2022 validation scores, not "
        "independent held-out test results."
    )

    st.divider()
    st.markdown("#### Extended training experiment")

    extended_path = (
        ROOT / "results/v7_scaling/extended_training_summary.md"
    )

    st.write(
        "Four experiments compared 30 and 45 epochs. "
        "All four selected epoch 27 as the best validation "
        "checkpoint; additional epochs did not improve "
        "the best validation ranking scores."
    )

    if extended_path.exists():
        with st.expander("Full extended-training report"):
            st.markdown(extended_path.read_text())



    st.divider()
    st.markdown("#### Fixed-global-batch training")

    fixed_path = (
        ROOT / "results/v7_scaling/fixed_global_batch_scaling.csv"
    )

    if fixed_path.exists():
        fixed = pd.read_csv(fixed_path)

        st.bar_chart(
            fixed.set_index("gpus")[["dates_per_second"]]
        )

        st.dataframe(
            fixed,
            hide_index=True,
            width="stretch"
        )

    st.caption(
        "Global batch size remained 16 at 4, 8, and 16 GPUs. "
        "The 2.501x speedup was an initial short-run measurement. "
        "The three-seed repeated benchmark below is the more complete result."
    )

    st.divider()
    st.markdown("#### Repeated fixed-global-batch training")
    repeated_path = ROOT / "results/v7_scaling/fixed_batch_repeated_summary.csv"
    if repeated_path.exists():
        repeated = pd.read_csv(repeated_path).sort_values("gpus")
        if {"gpus", "mean_dates_per_second", "sd_dates_per_second"}.issubset(repeated):
            st.bar_chart(repeated.set_index("gpus")[["mean_dates_per_second"]])
            st.dataframe(
                repeated.round(3), hide_index=True, width="stretch"
            )
            st.caption(
                "Global batch 16, 12 epochs per run, first two excluded "
                "from measurement. Three seeds per GPU count. "
                "49.99 to 148.53 trading-date examples/second from 4 to 16 GPUs "
                "(2.971x speedup; approximately 74.3% parallel efficiency)."
            )

    st.divider()
    st.markdown("#### Actual six-model ensemble inference")
    ensemble_path = ROOT / "results/v7_scaling/ensemble_inference_summary.csv"
    if ensemble_path.exists():
        ensemble = pd.read_csv(ensemble_path).sort_values("gpus")
        st.bar_chart(
            ensemble.set_index("gpus")[["ensemble_requests_per_second"]]
        )
        st.dataframe(ensemble.round(3), hide_index=True, width="stretch")
        st.caption(
            "Six frozen V7 checkpoints, 60 full-ensemble requests per "
            "configuration on 2022 validation dates; includes model "
            "forwards and distributed score aggregation, excludes "
            "checkpoint loading and market-data fetching. The 8-GPU "
            "configuration assigns six checkpoints to six ranks."
        )

    util_path = ROOT / "results/v7_scaling/gpu_utilization_profile.md"
    if util_path.exists():
        with st.expander("GPU utilization: one-second nvidia-smi samples"):
            st.markdown(util_path.read_text())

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
