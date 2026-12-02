"""Streamlit UI regression test for Tirth's measured NCCL page.

Run:
    python -m unittest discover -s tests -p 'test_nccl_dashboard.py' -v

CPU-only. Requires the existing Streamlit demo environment.
"""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "scripts" / "pages" / "7_NCCL_Communication_Benchmark.py"


class NCCLDashboardTests(unittest.TestCase):
    def test_page_renders_and_selector_changes_payload(self):
        app = AppTest.from_file(str(PAGE), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertEqual(len(app.selectbox), 1)
        self.assertEqual(app.selectbox[0].value, 64)
        self.assertIn("64 MiB", " ".join(e.body for e in app.subheader))
        self.assertTrue(any("4 GPUs" in e.message for e in app.success))
        self.assertTrue(any("8-GPU" in e.message for e in app.info))

        app.selectbox[0].set_value(16).run()
        self.assertEqual(len(app.exception), 0, [e.message for e in app.exception])
        self.assertEqual(app.selectbox[0].value, 16)
        self.assertIn("16 MiB", " ".join(e.body for e in app.subheader))


if __name__ == "__main__":
    unittest.main()
