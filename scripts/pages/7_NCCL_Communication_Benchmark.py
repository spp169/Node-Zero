"""Independent NCCL collective timing viewer; not model scaling."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "results" / "tirth_nccl" / "nccl_summary.csv"

st.set_page_config(page_title="NCCL Communication | Node Zero", layout="wide")
st.title("NCCL Communication Benchmark")
st.caption(
    "Measured synthetic float32 NCCL all-reduce on NERSC Perlmutter. "
    "These are communication microbenchmarks, NOT V7 training or inference results."
)

if not CSV.exists():
    st.error("Tracked benchmark summary is unavailable.")
    st.code(str(CSV))
    st.stop()

@st.cache_data
def load_summary(path: str, modified_ns: int):
    return pd.read_csv(path)

df = load_summary(str(CSV), CSV.stat().st_mtime_ns)
needed = {
    "slurm_job_id", "gpus", "message_mib", "trials",
    "mean_ms_per_collective", "sample_sd_ms", "payload_gib_per_s"
}
if not needed.issubset(df.columns) or df.empty:
    st.error("Benchmark CSV is empty or has missing fields.")
    st.stop()

df = df.sort_values(["message_mib", "gpus", "slurm_job_id"]).copy()
completed = sorted(df["gpus"].unique().tolist())
st.success(
    "Measured configurations in tracked CSV: "
    + ", ".join(f"{n} GPUs" for n in completed)
)
if 8 not in completed or 16 not in completed:
    st.info(
        "The 8-GPU and/or 16-GPU comparison is not yet in the tracked CSV. "
        "Pending Slurm jobs do not count as measurements. "
        "This page will show them only after validated outputs are added."
    )

sizes = sorted(df["message_mib"].unique().tolist())
size = st.selectbox(
    "Message payload for GPU-count comparison (MiB)",
    sizes,
    index=len(sizes) - 1,
)
same_size = df[df["message_mib"] == size].copy()
st.subheader(f"All-reduce latency — {size} MiB payload")
chart = (
    alt.Chart(same_size)
    .mark_point(filled=True, size=110)
    .encode(
        x=alt.X("gpus:Q", title="Number of GPUs", scale=alt.Scale(zero=False)),
        y=alt.Y(
            "mean_ms_per_collective:Q",
            title="Mean slowest-rank collective latency (ms)",
            scale=alt.Scale(zero=True),
        ),
        tooltip=[
            alt.Tooltip("gpus:Q", title="GPUs"),
            alt.Tooltip("mean_ms_per_collective:Q", format=".6f", title="Mean (ms)"),
            alt.Tooltip("sample_sd_ms:Q", format=".6f", title="Trial SD (ms)"),
            alt.Tooltip("slurm_job_id:N", title="Slurm job"),
        ],
    )
    .properties(height=360)
)
st.altair_chart(chart, use_container_width=True)
if len(completed) < 2:
    st.caption(
        "Only one GPU-count configuration has measured results. "
        "No multi-GPU scaling trend can be inferred yet."
    )

st.subheader("Recorded collective measurements")
st.dataframe(
    df[
        [
            "gpus", "message_mib", "mean_ms_per_collective",
            "sample_sd_ms", "payload_gib_per_s", "trials", "slurm_job_id"
        ]
    ].rename(
        columns={
            "gpus": "GPUs",
            "message_mib": "Message (MiB)",
            "mean_ms_per_collective": "Mean latency (ms)",
            "sample_sd_ms": "Trial SD (ms)",
            "payload_gib_per_s": "Payload / time (GiB/s)",
            "trials": "Trials",
            "slurm_job_id": "Slurm job",
        }
    ),
    hide_index=True,
    use_container_width=True,
)

st.subheader("Interpretation and limitations")
st.markdown(
    """
- The tests use **synthetic CUDA tensors**, not trained models, news data, or financial forecasts.
- Each trial measures **the slowest rank's elapsed time** for repeated NCCL SUM all-reduces.
- **Payload / time** is not NCCL bus bandwidth or physical interconnect throughput.
- Message size is held constant when comparing different GPU counts.
- One-node and multi-node placements have different communication topologies.
- Three trials in one job per GPU configuration do not establish across-job variance.
- **Higher GPU count does not imply a faster collective** or demonstrate V7 model speedup.
"""
)
st.caption(
    "Source: results/tirth_nccl/nccl_summary.csv. "
    "Regenerate from verified JSON artifacts with scripts/summarize_nccl_collectives.py."
)
