"""CPU-only tests for point-in-time financial graphs."""

import unittest

import numpy as np

from scripts.build_pit_financial_graph import PointInTimeGraph


class TestPointInTimeGraph(unittest.TestCase):

    def setUp(self):
        self.manifest = {
            "tickers": ["NVDA", "AMD", "TSM", "INTC"]
        }
        self.dates = np.array([
            "2021-01-28",
            "2021-01-29",
            "2021-02-01",
        ], dtype="datetime64[D]")

    @staticmethod
    def edge(source, target, kind, known="2021-01-29"):
        return {
            "source": source,
            "target": target,
            "relationship": kind,
            "weight": "1.0",
            "effective_date": known,
            "known_date": known,
            "source_url": "https://example.org/test",
        }

    def test_future_relationship_excluded(self):
        pit = PointInTimeGraph(
            self.manifest,
            [self.edge("AMD", "NVDA", "competitor")],
            self.dates,
        )

        graph, _ = pit.graph_for_index(0)
        self.assertEqual(np.count_nonzero(graph), 0)

    def test_same_day_relationship_excluded(self):
        pit = PointInTimeGraph(
            self.manifest,
            [self.edge("AMD", "NVDA", "competitor")],
            self.dates,
        )

        graph, _ = pit.graph_for_index(1)
        self.assertEqual(np.count_nonzero(graph), 0)

    def test_relationship_available_after_publication(self):
        pit = PointInTimeGraph(
            self.manifest,
            [self.edge("AMD", "NVDA", "competitor")],
            self.dates,
        )

        graph, _ = pit.graph_for_index(2)
        self.assertEqual(graph[0, 1, 0], 1.0)
        self.assertEqual(graph[1, 0, 0], 1.0)

    def test_supplier_direction(self):
        pit = PointInTimeGraph(
            self.manifest,
            [self.edge("TSM", "NVDA", "supplier")],
            self.dates,
        )

        graph, _ = pit.graph_for_index(2)
        self.assertEqual(graph[0, 2, 1], 1.0)
        self.assertEqual(graph[2, 0, 1], 0.0)

    def test_industry_channel(self):
        pit = PointInTimeGraph(
            self.manifest,
            [self.edge("AMD", "INTC", "industry")],
            self.dates,
        )

        graph, _ = pit.graph_for_index(2)
        self.assertEqual(graph[1, 3, 2], 1.0)
        self.assertEqual(graph[3, 1, 2], 1.0)

    def test_graph_preserves_ticker_order(self):
        pit = PointInTimeGraph(
            self.manifest, [], self.dates
        )

        graph, report = pit.graph_for_index(0)
        self.assertEqual(graph.shape, (4, 4, 3))
        self.assertEqual(
            report["ticker_order"],
            self.manifest["tickers"]
        )

    def test_invalid_index_rejected(self):
        pit = PointInTimeGraph(
            self.manifest, [], self.dates
        )

        with self.assertRaises(IndexError):
            pit.graph_for_index(3)

        with self.assertRaises(IndexError):
            pit.graph_for_index(-1)

    def test_invalid_dates_rejected(self):
        with self.assertRaises(ValueError):
            PointInTimeGraph(
                self.manifest, [],
                np.array(
                    ["2021-02-01", "2021-01-28"],
                    dtype="datetime64[D]"
                )
            )

    def test_cached_graph_is_read_only(self):
        pit = PointInTimeGraph(
            self.manifest, [], self.dates
        )
        graph, _ = pit.graph_for_index(0)

        with self.assertRaises(ValueError):
            graph[0, 1, 0] = 1.0


if __name__ == "__main__":
    unittest.main()
