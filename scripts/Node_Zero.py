"""Professional Streamlit entrypoint: run scripts/Node_Zero.py.

The full application remains in nodezero_app.py to preserve existing
test and experiment imports. Streamlit names the sidebar home page
from this entrypoint, so users see "Node Zero" rather than "nodezero app".
"""
import nodezero_app  # noqa: F401
