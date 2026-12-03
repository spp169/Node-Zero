"""Historical V7 evaluation dashboard using frozen research results."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "demo_data/v7_frozen_2023/ensemble_top20"

st.set_page_config(
    page_title="V7 Model Evaluation Lab",
    page_icon="📊",
    layout="wide",
)

st.title("V7 Model Evaluation Lab")
st.caption(
    "Historical 2023 research backtest using frozen V7 ensemble "
    "rankings. Not live predictions or investment recommendations."
)

required = [
    DATA / "summary.json",
    DATA / "equity_curves.csv",
    DATA / "daily_trades.csv",
]

missing = [str(path) for path in required if not path.exists()]

if missing:
    st.error("Required evaluation files are missing.")
    st.code("\n".join(missing))
    st.stop()


@st.cache_data
def load_results():
    summary = json.loads((DATA / "summary.json").read_text())
    equity = pd.read_csv(DATA / "equity_curves.csv")
    trades = pd.read_csv(DATA / "daily_trades.csv")
    return summary, equity, trades


summary, equity, trades = load_results()

results = summary["results"]
strategies = list(results.keys())

st.subheader("Historical portfolio performance")

selected = st.selectbox(
    "Select a strategy",
    strategies,
    index=strategies.index("Top20") if "Top20" in strategies else 0,
)

metrics = results[selected]

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total Return",
    f"{metrics['total_return']:.2%}",
)
c2.metric(
    "Annualized Volatility",
    f"{metrics['annualized_volatility']:.2%}",
)
c3.metric(
    "Maximum Drawdown",
    f"{metrics['max_drawdown']:.2%}",
)
c4.metric(
    "Sharpe (0% Risk-Free)",
    f"{metrics['sharpe_zero_rf']:.2f}"
    if metrics["sharpe_zero_rf"] is not None
    else "N/A",
)

st.divider()

st.subheader("Strategy comparison")

table = pd.DataFrame(
    [
        {
            "Strategy": name,
            "Total Return (%)": data["total_return"] * 100,
            "Annualized Volatility (%)":
                data["annualized_volatility"] * 100,
            "Maximum Drawdown (%)":
                data["max_drawdown"] * 100,
            "Sharpe": data["sharpe_zero_rf"],
        }
        for name, data in results.items()
    ]
)

st.dataframe(
    table,
    hide_index=True,
    use_container_width=True,
)

st.divider()

st.subheader("Portfolio growth")

available = [
    name for name in strategies
    if name in equity.columns
]

default = [
    name for name in ["Top20", "SPY", "QQQ"]
    if name in available
]

chosen = st.multiselect(
    "Strategies to display",
    available,
    default=default,
)

if chosen:
    chart_data = equity.copy()
    chart_data["asof_date"] = pd.to_datetime(
        chart_data["asof_date"]
    )

    st.line_chart(
        chart_data.set_index("asof_date")[chosen],
        y_label="Growth of $1",
    )
else:
    st.info("Select at least one strategy.")

st.divider()

st.subheader("Historical trade analysis")

trade_strategy = st.selectbox(
    "Inspect trades for",
    strategies,
    key="trade_strategy",
)

filtered = trades[
    trades["strategy"] == trade_strategy
].copy()

if not filtered.empty:
    avg_turnover = filtered["turnover"].mean()
    avg_fee = filtered["fee_fraction"].mean()

    left, right = st.columns(2)

    left.metric(
        "Average Daily Turnover",
        f"{avg_turnover:.2%}",
    )
    right.metric(
        "Average Daily Fee Fraction",
        f"{avg_fee:.3%}",
    )

    columns = [
        "asof_date",
        "entry_open",
        "exit_open",
        "net_return",
        "turnover",
        "number_holdings",
        "tickers",
    ]

    st.dataframe(
        filtered[
            [col for col in columns if col in filtered.columns]
        ],
        hide_index=True,
        use_container_width=True,
    )
else:
    st.info("No trades available for this strategy.")

st.divider()

st.subheader("Methodology and limitations")

st.write(
    f"**Execution:** {summary.get('execution', 'Not specified')}"
)
st.write(
    "**Transaction cost:** "
    f"{summary['transaction_cost_bps_one_way']} "
    "basis points per one-way turnover unit."
)
st.write(
    f"**Evaluation period:** "
    f"{metrics['start']} to {metrics['end']}"
)

for warning in summary.get("caveats", []):
    st.warning(warning)

st.info(
    "The model was trained to forecast close-to-close returns, "
    "while this portfolio simulation evaluates next-open to "
    "following-open trading returns. Historical stock-universe "
    "selection also has survivorship and eligibility limitations. "
    "The 2023 test period has already been examined by the team."
)
