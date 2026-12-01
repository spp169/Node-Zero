"""Friendly Streamlit entrypoint for the Node Zero research dashboard.

Run `python -m streamlit run scripts/Node_Zero.py`.
Reexecute the underlying dashboard on every Streamlit rerun; a simple Python
import would cache the module and break widget interactions.
"""
from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).with_name("nodezero_app.py")),
    run_name="__main__",
)
