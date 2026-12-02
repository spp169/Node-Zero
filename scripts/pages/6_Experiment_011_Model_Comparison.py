"""Experiment 011: historical binary-classification model comparison."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "demo_data" / "exp011_validation"

st.set_page_config(
    page_title="Experiment 011 | Node Zero",
    page_icon="📊",
    layout="wide",
)

st.title("Experiment 011 — Model Comparison")

st.caption(
    "Historical AAPL/MSFT binary close-to-close classification experiment. "
    "This is separate from the Node Zero V7 portfolio backtest."
)

try:
    predictions = pd.read_csv(DATA_DIR / "predictions.csv")
    metrics = json.loads((DATA_DIR / "metrics.json").read_text())
    audit = (DATA_DIR / "news_source_audit.md").read_text()
except (FileNotFoundError, ValueError, KeyError) as exc:
    st.error(f"Unable to load Experiment 011 evaluation artifacts: {exc}")
    st.stop()

required = {
    "seed", "date", "stock", "actual",
    "price_prediction", "multimodal_prediction"
}

if not required.issubset(predictions.columns):
    st.error("The prediction file is missing required columns.")
    st.stop()

predictions["date"] = pd.to_datetime(predictions["date"])
predictions["price_correct"] = (
    predictions["price_prediction"] == predictions["actual"]
)
predictions["multimodal_correct"] = (
    predictions["multimodal_prediction"] == predictions["actual"]
)

price_accuracy = predictions["price_correct"].mean()
news_accuracy = predictions["multimodal_correct"].mean()
improvement = (news_accuracy - price_accuracy) * 100

st.subheader("Overall observed performance")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Price-only accuracy", f"{price_accuracy:.2%}")
c2.metric("Price + news accuracy", f"{news_accuracy:.2%}")
c3.metric("Accuracy difference", f"{improvement:+.2f} pp")
c4.metric("Seeded prediction records", f"{len(predictions):,}")

st.info(
    "The same historical stock-date observations are evaluated across "
    "five seeds. These 630 records are not 630 independent market events. "
    "An observed improvement does not establish statistical significance."
)

st.divider()

st.subheader("Accuracy across random seeds")

by_seed = (
    predictions.groupby("seed", sort=True)[
        ["price_correct", "multimodal_correct"]
    ]
    .mean()
    .mul(100)
    .reset_index()
    .rename(
        columns={
            "price_correct": "Price only",
            "multimodal_correct": "Price + news",
        }
    )
)

chart_data = by_seed.melt(
    id_vars="seed",
    value_vars=["Price only", "Price + news"],
    var_name="Model",
    value_name="Accuracy (%)",
)

chart_data["seed"] = chart_data["seed"].astype(str)

import altair as alt

accuracy_chart = (
    alt.Chart(chart_data)
    .mark_bar()
    .encode(
        x=alt.X(
            "seed:N",
            title="Random seed",
            sort=["42", "123", "456", "789", "2026"],
        ),
        xOffset="Model:N",
        y=alt.Y(
            "Accuracy (%):Q",
            title="Accuracy (%)",
            scale=alt.Scale(domain=[0, 100]),
        ),
        color=alt.Color("Model:N", title="Model"),
        tooltip=[
            "seed:N",
            "Model:N",
            alt.Tooltip("Accuracy (%):Q", format=".2f"),
        ],
    )
    .properties(height=320)
)

st.altair_chart(accuracy_chart, use_container_width=True)

by_seed["Difference (pp)"] = (
    by_seed["Price + news"] - by_seed["Price only"]
)

st.dataframe(
    by_seed.style.format(
        {
            "Price only": "{:.2f}%",
            "Price + news": "{:.2f}%",
            "Difference (pp)": "{:+.2f}",
        }
    ),
    hide_index=True,
    use_container_width=True,
)

improved_seeds = int((by_seed["Difference (pp)"] > 0).sum())

st.write(
    f"The multimodal model had higher accuracy in "
    f"**{improved_seeds} of {len(by_seed)} seeds**."
)

st.divider()

st.subheader("Explore individual stocks and seeds")

stock_options = ["ALL"] + sorted(predictions["stock"].unique().tolist())
seed_options = ["ALL"] + sorted(predictions["seed"].unique().tolist())

left, right = st.columns(2)

with left:
    selected_stock = st.selectbox("Stock", stock_options)

with right:
    selected_seed = st.selectbox("Random seed", seed_options)

filtered = predictions.copy()

if selected_stock != "ALL":
    filtered = filtered[filtered["stock"] == selected_stock]

if selected_seed != "ALL":
    filtered = filtered[filtered["seed"] == selected_seed]

a, b, c = st.columns(3)

a.metric("Records", len(filtered))
b.metric("Price-only accuracy", f"{filtered['price_correct'].mean():.2%}")
c.metric(
    "Price + news accuracy",
    f"{filtered['multimodal_correct'].mean():.2%}",
)

st.subheader("Confusion matrices")

def confusion_table(data, prediction_column):
    matrix = pd.crosstab(
        data["actual"],
        data[prediction_column],
    )
    matrix = matrix.reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )
    matrix.index = ["Actual 0", "Actual 1"]
    matrix.columns = ["Predicted 0", "Predicted 1"]
    return matrix


cm_left, cm_right = st.columns(2)

with cm_left:
    st.markdown("**Price-only model**")
    st.dataframe(
        confusion_table(filtered, "price_prediction"),
        use_container_width=True,
    )

with cm_right:
    st.markdown("**Price + news model**")
    st.dataframe(
        confusion_table(filtered, "multimodal_prediction"),
        use_container_width=True,
    )

st.caption(
    "Confusion matrix rows are actual classes; columns are predicted classes. "
    "Classes 0 and 1 are the experiment's binary close-to-close labels."
)

st.divider()

st.subheader("When did adding news help?")

fixed = (
    ~filtered["price_correct"] & filtered["multimodal_correct"]
).sum()

harmed = (
    filtered["price_correct"] & ~filtered["multimodal_correct"]
).sum()

both_correct = (
    filtered["price_correct"] & filtered["multimodal_correct"]
).sum()

both_wrong = (
    ~filtered["price_correct"] & ~filtered["multimodal_correct"]
).sum()

comparison = pd.DataFrame(
    {
        "Outcome": [
            "News fixed price-model error",
            "News harmed correct prediction",
            "Both models correct",
            "Both models wrong",
        ],
        "Records": [
            int(fixed),
            int(harmed),
            int(both_correct),
            int(both_wrong),
        ],
    }
)

st.bar_chart(comparison, x="Outcome", y="Records")

st.dataframe(
    comparison,
    hide_index=True,
    use_container_width=True,
)

st.divider()

st.subheader("Research context and limitations")

st.markdown(
    """
- **Task:** Binary close-to-close classification for AAPL and MSFT.
- **Evaluation period:** July–September 2023.
- **Experiment:** Five seeded runs, not the full V7 model.
- **Repeated observations:** The same stock-date examples appear across seeds.
- **Significance:** The observed mean improvement is not proof of a
  statistically reliable or deployable advantage.
- **News timing:** Scheduled session close was used for alignment, rather
  than the proposed 30-minute post-close delay.
- **Data availability:** The source audit cannot independently establish
  original publication or model-availability times.
- **Trading performance:** Classification accuracy does not establish
  profitability or account for execution costs.
"""
)

with st.expander("News-source audit"):
    st.markdown(audit)

with st.expander("Experiment provenance"):
    st.write("Recorded experiment commit:", metrics.get("git_commit", "Unknown"))
    st.write(
        "Random seeds:",
        [run.get("seed") for run in metrics.get("runs", [])],
    )

st.caption(
    "Historical research only. No live forecasts or investment recommendations."
)
