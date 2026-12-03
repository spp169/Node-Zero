"""Streamlit UI regression test for Tirth's measured NCCL page.

Run:
    python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v

CPU-only. Requires the existing Streamlit demo environment.
"""
import csv
import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None  # PyTorch-only test environments lack optional Streamlit.



ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "scripts" / "pages" / "7_NCCL_Communication_Benchmark.py"
SUMMARY = ROOT / "results" / "tirth_nccl" / "nccl_summary.csv"


@unittest.skipIf(AppTest is None, "Streamlit is not installed in this Python environment")
class NCCLDashboardTests(unittest.TestCase):
    def test_page_renders_and_selector_changes_payload(self):
        app = AppTest.from_file(str(PAGE), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(app.selectbox[0].value, 64)
        self.assertIn("64 MiB", " ".join(e.body for e in app.subheader))
        self.assertGreaterEqual(len(app.success), 1)
        # The pending-results notice should disappear when both larger jobs exist.
        with SUMMARY.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        measured = {int(row["gpus"]) for row in rows}
        self.assertIn(4, measured)
        if {8, 16}.issubset(measured):
            self.assertEqual(len(app.info), 0)
            self.assertEqual(len(rows), 9)
        else:
            self.assertGreaterEqual(len(app.info), 1)

        app.selectbox[0].set_value(16).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertEqual(app.selectbox[0].value, 16)
        self.assertIn("16 MiB", " ".join(e.body for e in app.subheader))


if __name__ == "__main__":
    unittest.main()
