"""Node Zero unified historical research application.

Run with:
    streamlit run scripts/nodezero_app.py

Historical research only. No live orders or current model forecasts.
"""
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

# Streamlit and AppTest can execute this file without the repository root
# on sys.path. Import the sibling helper using its absolute script directory.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from portfolio_replay import build_account_replay
from ui_style import apply_theme


ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "runs/portfolio_test/v7_frozen_2023"
if not TEST.exists():
    TEST = ROOT / "demo_data/v7_frozen_2023"

st.set_page_config(
    page_title="Node Zero | Historical Financial Research",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()

with st.sidebar:
    st.title("NODE ZERO")
    st.caption("Distributed Financial Intelligence")
    st.divider()
    st.caption("V7 · Frozen 2023 evaluation")
    st.caption("Historical research and GPU benchmarking")
    st.divider()
    st.caption("Research only · No live orders")

st.title("Node Zero")
st.caption(
    "Distributed Transformer research · Historical stock rankings · "
    "GPU performance"
)

st.warning(
    "Frozen 2023 research evaluation, not live investing. The V7 Top-20 "
    "backtest returned −17.77%, versus SPY +25.35%. "
    "Model rank scores are not calibrated return forecasts."
)

tabs = st.tabs([
    "V7 Portfolio Backtest",
    "Historical Stock Rankings",
    "Distributed GPU Results",
    "Project & Methods",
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
    st.subheader("V7 Top-20 Strategy · 2023 Held-Out Backtest")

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

    st.markdown("#### Hypothetical account replay")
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

    st.markdown("#### Selected Top-20 model stocks")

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
    st.subheader("Historical Stock Rankings")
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
    st.subheader("Distributed GPU Performance")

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

        chart = (
            alt.Chart(inference)
            .mark_bar()
            .encode(
                x=alt.X("gpus:O", title="Allocated GPUs"),
                y=alt.Y(
                    "requests_per_second:Q",
                    title="Completed requests per second",
                    scale=alt.Scale(zero=True),
                ),
                tooltip=[
                    alt.Tooltip("gpus:O", title="GPUs"),
                    alt.Tooltip(
                        "requests_per_second:Q",
                        title="Requests/s",
                        format=".2f",
                    ),
                ],
            )
            .properties(height=280)
        )
        st.altair_chart(chart, use_container_width=True)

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
    st.markdown("#### FinBERT news ablation · 2022 validation")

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
            ],
            stack=False,
            x_label="Training seed",
            y_label="Best 2022 validation Spearman IC",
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
    st.markdown("#### Six-model ensemble inference · 2022 validation")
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


    st.divider()
    st.markdown("#### Transformer depth · Controlled four-GPU study")
    depth4_path = ROOT / "results/v7_scaling/regular4gpu_depth_summary.csv"
    if depth4_path.exists():
        depth4 = pd.read_csv(depth4_path).sort_values("layers")
        st.bar_chart(
            depth4.set_index("layers")[["mean_dates_per_second_after_warmup"]]
        )
        st.dataframe(depth4.round(5), hide_index=True, width="stretch")
        st.caption(
            "Six, twelve and eighteen Transformer layers; four GPUs, "
            "seed 42, 12 short epochs with up to 80 steps each. "
            "The first two epochs are excluded from throughput. "
            "Validation IC comes from 2022, not the frozen 2023 test."
        )
    else:
        st.caption(
            "Four-GPU depth jobs have finished in Slurm. Publish the "
            "verified summary with scripts/summarize_v7_depth_regular4gpu.py "
            "to display the measured results here."
        )

    st.markdown("#### Transformer depth · Sixteen-GPU full-training study")
    depth16_path = ROOT / "results/v7_scaling/full16gpu_depth_summary.csv"
    if depth16_path.exists():
        depth16 = pd.read_csv(depth16_path).sort_values(["layers", "seed"])
        means = depth16.groupby("layers", as_index=False)[
            ["aggregate_date_examples_per_second", "best_2022_val_spearman_ic"]
        ].mean()
        st.bar_chart(
            means.set_index("layers")[["aggregate_date_examples_per_second"]]
        )
        st.dataframe(depth16.round(5), hide_index=True, width="stretch")
        st.caption(
            "Six versus eighteen layers across seeds 42 and 123; "
            "16 GPUs and 30 full epochs per run. Plotted throughput is "
            "averaged across available completed seeds. Validation IC "
            "is checkpoint-selected from 2022. This is a model-depth "
            "study, not evidence of improved 2023 investment returns."
        )
    else:
        st.caption(
            "All four depth jobs completed on 16 GPUs, but the "
            "per-run metrics have not yet been imported into the "
            "portable demo. Run scripts/summarize_v7_depth_full16gpu.py "
            "and publish its validated small CSV summary."
        )


    st.markdown("#### News-branch learning-rate ablation · 16 GPUs")
    lr_path = ROOT / "results/v7_scaling/news_learning_rate_16gpu.csv"
    paired_path = ROOT / "results/v7_scaling/news_learning_rate_16gpu_paired.csv"
    if lr_path.exists():
        lr_table = pd.read_csv(lr_path)
        st.dataframe(lr_table.round(6), hide_index=True, width="stretch")
        if paired_path.exists():
            paired_lr = pd.read_csv(paired_path)
            st.bar_chart(
                paired_lr.set_index("seed")[
                    ["equal_lr_ic", "separate_lr_ic"]
                ],
                stack=False,
            )
            st.caption(
                "Paired 2022 validation IC: price LR=0.0003 in all runs, "
                "news LR=0.0001 (separate) versus 0.0003 (equal). "
                "Twelve Transformer layers, two seeds, 30 full epochs "
                "and 16 GPUs. These are exploratory validation results; "
                "they do not establish profitability on the frozen 2023 test."
            )
        else:
            st.caption("Paired seed comparison is not yet validated.")
    else:
        st.caption(
            "A controlled 16-GPU paired-seed price/news learning-rate "
            "study has launch scripts, but no complete measured results "
            "have been published yet."
        )


    st.divider()
    st.markdown("#### Final extended learning-rate study · December 2026")
    st.caption(
        "Five paired 30-epoch seeds and a separate 90-epoch training-duration "
        "control were submitted for 16 A100 GPUs. This section displays "
        "only verified metrics saved to the repository; a queued job is "
        "not a measured result."
    )

    final_all_path = ROOT / "results/v7_scaling/final_lr_all_verified_20261201.csv"
    final_30_path = ROOT / "results/v7_scaling/final_lr_pairs_30epoch_20261201.csv"
    final_90_path = ROOT / "results/v7_scaling/final_lr_pairs_90epoch_20261201.csv"

    if final_30_path.exists():
        final_30 = pd.read_csv(final_30_path)
        if {"seed", "equal_lr_ic", "separate_lr_ic", "separate_minus_equal_ic"}.issubset(final_30):
            st.markdown("**Paired learning rates · 30 epochs**")
            st.bar_chart(
                final_30.set_index("seed")[["equal_lr_ic", "separate_lr_ic"]],
                stack=False,
                x_label="Random seed",
                y_label="Best 2022 validation Spearman IC",
            )
            st.dataframe(final_30.round(6), hide_index=True, width="stretch")
            if len(final_30) == 5 and final_30["seed"].nunique() == 5:
                st.metric(
                    "Five-seed mean (separate minus equal IC)",
                    f"{final_30['separate_minus_equal_ic'].mean():+.6f}",
                )
                st.caption(
                    "The mean is an exploratory checkpoint-selected validation "
                    "comparison. It is not a 2023 held-out result or a "
                    "profitable trading strategy claim."
                )
            else:
                st.info(
                    f"Only {len(final_30)} of five matched seed pairs "
                    "have verified CSV results. The five-seed conclusion "
                    "remains pending."
                )
        else:
            st.warning("The final 30-epoch CSV has unexpected columns.")
    else:
        st.info(
            "The final five-seed CSV has not been published yet. "
            "The 30-epoch jobs must finish and pass log validation first."
        )

    if final_90_path.exists():
        final_90 = pd.read_csv(final_90_path)
        if {"seed", "equal_lr_ic", "separate_lr_ic"}.issubset(final_90):
            st.markdown("**Longer training · 90 epochs, seed 42**")
            st.dataframe(final_90.round(6), hide_index=True, width="stretch")
            if final_all_path.exists():
                full = pd.read_csv(final_all_path)
                need = {"seed", "variant", "epochs_completed",
                        "best_first30_2022_validation_ic",
                        "best_after30_2022_validation_ic"}
                if need.issubset(full):
                    long = full.loc[
                        (full["seed"] == 42) & (full["epochs_completed"] == 90),
                        ["variant", "best_first30_2022_validation_ic",
                         "best_after30_2022_validation_ic", "best_epoch_zero_based"],
                    ]
                    if len(long) == 2:
                        st.dataframe(long.round(6), hide_index=True, width="stretch")
                        st.caption(
                            "For each 90-epoch run, this shows the best validation "
                            "IC in epochs 1–30 versus 31–90. These are two "
                            "independent training runs, not a continuation of "
                            "the previous 30-epoch checkpoint."
                        )
        else:
            st.warning("The final 90-epoch CSV has unexpected columns.")
    else:
        st.caption(
            "90-epoch comparison awaiting both fully validated training logs."
        )

with tabs[3]:
    st.subheader("Project Scope, Methods & Findings")
    st.write(
        "Node Zero is a distributed deep-learning research "
        "project combining historical stock-market features, "
        "FinBERT news embeddings, Transformer forecasting, "
        "portfolio simulation, and GPU performance evaluation."
    )

    st.markdown("#### Evaluation design")
    st.write(
        "**Train:** 2,868 trading-date examples (2010–2021). "
        "**Validation:** 246 (2022). **Frozen test:** 245 (2023). "
        "Each signal uses price features and precomputed FinBERT "
        "news embeddings; six checkpoints produce cross-sectional ranks."
    )

    st.markdown("#### Results")
    st.write(
        "The six-checkpoint Top-20 strategy returned −12.52% in "
        "exploratory 2022 validation and −17.77% in the frozen "
        "2023 test, versus SPY +25.35% in 2023. The strategy "
        "did not generalize to the held-out year."
    )

    st.markdown("#### Research limitations")
    st.write(
        "The fixed 125-stock universe introduces survivorship bias; "
        "news availability timestamps have limitations; "
        "the relationship tensor is a zero-valued placeholder; "
        "and the 2023 test shows strategy underperformance. "
        "The separate 58-day selective paper replay is not the "
        "same evaluation as this V7 Top-20 backtest."
    )
