"""Point-in-time graph-aware FinBERT dataset for V7."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from nodezero_v6.news_dataset import V6NewsDataset
from scripts.build_pit_financial_graph import PointInTimeGraph


class V7GraphNewsDataset(V6NewsDataset):
    def __init__(
        self,
        root,
        split,
        news_index,
        relationships_csv="graph_data/company_relationships.csv",
        use_news=True,
    ):
        super().__init__(
            root, split, news_index=news_index, use_news=use_news
        )

        with Path(relationships_csv).open(newline="") as f:
            relationships = list(csv.DictReader(f))

        manifest = json.loads(
            (Path(root) / "manifest.json").read_text()
        )

        dates = np.load(
            Path(root) / "dates.npy",
            allow_pickle=False,
            mmap_mode="r",
        )

        self.pit_graph = PointInTimeGraph(
            manifest, relationships, dates
        )

    def __getitem__(self, k):
        item = super().__getitem__(k)

        date_index = int(self.indices[k])
        graph, _ = self.pit_graph.graph_for_index(date_index)

        # Copy because cached graph arrays are read-only.
        item["relation"] = torch.from_numpy(
            np.array(graph, dtype=np.float32, copy=True)
        )

        return item
