"""Unit tests for Node Zero's financial relationship graph."""

import unittest
import numpy as np

from scripts.build_financial_graph import build_graph


class TestFinancialGraph(unittest.TestCase):

    def setUp(self):
        self.manifest = {
            "tickers": ["NVDA", "AMD", "TSM", "AVGO"]
        }

    def relationship(
        self, source, target, kind,
        effective="2020-01-01",
        known="2020-01-01",
        weight="1.0"
    ):
        return {
            "source": source,
            "target": target,
            "relationship": kind,
            "weight": weight,
            "effective_date": effective,
            "known_date": known,
            "source_url": "https://example.org/test",
        }

    def test_empty_graph(self):
        graph, report = build_graph(
            self.manifest, [], "2021-12-31"
        )

        self.assertEqual(graph.shape, (4, 4, 3))
        self.assertEqual(np.count_nonzero(graph), 0)
        self.assertEqual(report["accepted_relationships"], 0)

    def test_competitors_are_bidirectional(self):
        rows = [
            self.relationship("NVDA", "AMD", "competitor")
        ]

        graph, _ = build_graph(
            self.manifest, rows, "2021-12-31"
        )

        self.assertEqual(graph[0, 1, 0], 1.0)
        self.assertEqual(graph[1, 0, 0], 1.0)
        self.assertEqual(np.count_nonzero(graph), 2)

    def test_supplier_is_directional(self):
        rows = [
            self.relationship("TSM", "NVDA", "supplier")
        ]

        graph, _ = build_graph(
            self.manifest, rows, "2021-12-31"
        )

        # TSM supplies NVDA: NVDA receives information from TSM.
        self.assertEqual(graph[0, 2, 1], 1.0)
        self.assertEqual(graph[2, 0, 1], 0.0)

    def test_industry_is_bidirectional(self):
        rows = [
            self.relationship("NVDA", "AVGO", "industry")
        ]

        graph, _ = build_graph(
            self.manifest, rows, "2021-12-31"
        )

        self.assertEqual(graph[0, 3, 2], 1.0)
        self.assertEqual(graph[3, 0, 2], 1.0)

    def test_future_relationship_excluded(self):
        rows = [
            self.relationship(
                "NVDA", "AMD", "competitor",
                known="2024-01-01"
            )
        ]

        graph, report = build_graph(
            self.manifest, rows, "2021-12-31"
        )

        self.assertEqual(np.count_nonzero(graph), 0)
        self.assertEqual(report["skipped_future"], 1)

    def test_duplicate_rejected(self):
        rows = [
            self.relationship("NVDA", "AMD", "competitor"),
            self.relationship("AMD", "NVDA", "competitor")
        ]

        with self.assertRaises(ValueError):
            build_graph(self.manifest, rows, "2021-12-31")

    def test_invalid_weight_rejected(self):
        rows = [
            self.relationship(
                "NVDA", "AMD", "competitor",
                weight="2.0"
            )
        ]

        with self.assertRaises(ValueError):
            build_graph(self.manifest, rows, "2021-12-31")

    def test_ticker_order_preserved(self):
        graph, report = build_graph(
            self.manifest, [], "2021-12-31"
        )

        self.assertEqual(
            report["ticker_order"],
            self.manifest["tickers"]
        )


if __name__ == "__main__":
    unittest.main()
