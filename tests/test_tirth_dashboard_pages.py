"""CPU-only Streamlit regression checks for Tirth's two evaluation pages.

Run with Streamlit installed:
    python -m unittest discover -s tests -p 'test_tirth_dashboard_pages.py' -v

Skipped (rather than failing test collection) in PyTorch-only environments.
"""
import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None


ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "scripts" / "pages"


@unittest.skipIf(AppTest is None, "Streamlit is not installed in this environment")
class TirthEvaluationPagesTests(unittest.TestCase):
    def test_v7_evaluation_lab_renders_and_changes_strategy(self):
        page = PAGES / "3_V7_Model_Evaluation_Lab.py"
        app = AppTest.from_file(str(page), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.selectbox), 2)
        self.assertIn("Top20", app.selectbox[0].options)
        self.assertGreaterEqual(len(app.metric), 4)
        other = next((name for name in app.selectbox[0].options if name != "Top20"), None)
        self.assertIsNotNone(other)
        app.selectbox[0].set_value(other).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox[0].value, other)

    def test_experiment_011_renders_and_filters_stock(self):
        page = PAGES / "6_Experiment_011_Model_Comparison.py"
        app = AppTest.from_file(str(page), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.selectbox), 2)
        self.assertIn("AAPL", app.selectbox[0].options)
        self.assertIn("MSFT", app.selectbox[0].options)
        self.assertGreaterEqual(len(app.metric), 4)
        app.selectbox[0].set_value("AAPL").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox[0].value, "AAPL")


if __name__ == "__main__":
    unittest.main()
