"""Shared visual styling for the Node Zero portable Streamlit demo."""
import streamlit as st

STYLE = """
<style>
/* Global typography and content width. Streamlit theme controls light/dark mode. */
.block-container { max-width: 1380px; padding-top: 1.6rem; padding-bottom: 2.5rem; }
h1, h2, h3 { letter-spacing: -0.025em; }
div[data-testid="stMetric"] {
    background: #f3f6fa !important;
    border: 1px solid #dbe3ee !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] * {
    color: #122943 !important;
    opacity: 1 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] * {
    color: #42546b !important;
    opacity: 1 !important;
}
</style>
"""

def apply_theme() -> None:
    """Apply the same accessible metric-card contrast across every page."""
    st.markdown(STYLE, unsafe_allow_html=True)
