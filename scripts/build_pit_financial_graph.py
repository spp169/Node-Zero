"""Point-in-time financial relationship graphs for Node Zero V7."""

from datetime import date, timedelta

import numpy as np

from scripts.build_financial_graph import build_graph


class PointInTimeGraph:
    """Generate graphs using relationships known before each trading date."""

    def __init__(self, manifest, relationships, dates):
        self.manifest = manifest
        self.relationships = list(relationships)
        self.dates = np.asarray(dates)

        if self.dates.ndim != 1:
            raise ValueError("Trading dates must be one-dimensional")

        if not np.issubdtype(self.dates.dtype, np.datetime64):
            raise ValueError("Trading dates must use datetime64")

        if len(self.dates) == 0 or np.isnat(self.dates).any():
            raise ValueError("Missing or invalid trading dates")

        if np.any(self.dates[1:] <= self.dates[:-1]):
            raise ValueError("Trading dates must be strictly increasing")

        self.cache = {}

    def graph_for_date(self, trading_date):
        """Return [S,S,3] graph known before trading_date."""

        day = date.fromisoformat(
            np.datetime_as_string(
                np.datetime64(trading_date, "D"), unit="D"
            )
        )

        cutoff = (day - timedelta(days=1)).isoformat()

        if cutoff not in self.cache:
            graph, report = build_graph(
                self.manifest, self.relationships, cutoff
            )
            graph.setflags(write=False)
            self.cache[cutoff] = (graph, report)

        return self.cache[cutoff]

    def graph_for_index(self, index):
        """Return graph for a dataset trading-date index."""

        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Index must be an integer")

        if not isinstance(index, (int, np.integer)):
            raise TypeError("Index must be an integer")

        if index < 0 or index >= len(self.dates):
            raise IndexError("Trading-date index out of range")

        return self.graph_for_date(self.dates[index])
