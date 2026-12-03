"""Verify original-feedback requirements in the actual V7 model code."""
import torch
import pytest

from nodezero_v7.model import NodeZeroV7, make_optimizer_v7
from nodezero_v7.graph_model import NodeZeroV7Graph


def test_price_and_news_learning_rates_differ():
    model = NodeZeroV7(
        market_features=16, news_features=768,
        hidden=32, heads=4, layers=1, max_history=128,
    )
    opt = make_optimizer_v7(
        model, price_lr=3e-4, news_lr=1e-4,
        graph_lr=2e-4, head_lr=3e-4,
    )
    rates = {group["label"]: group["lr"] for group in opt.param_groups}
    assert rates == {
        "price": 3e-4,
        "news": 1e-4,
        "graph": 2e-4,
        "head": 3e-4,
    }
    assert rates["price"] == pytest.approx(3 * rates["news"], rel=1e-12)


def test_zero_relation_tensor_has_no_competitor_effect():
    torch.manual_seed(6)
    model = NodeZeroV7Graph(
        market_features=16, news_features=768,
        hidden=32, heads=4, layers=1, max_history=128,
    ).eval()
    market = torch.randn(1, 2, 6, 16)
    news = torch.randn(1, 2, 2, 768)
    news_mask = torch.zeros(1, 2, 2, dtype=torch.bool)
    relation = torch.zeros(2, 2, 3)
    asset_mask = torch.ones(1, 2, dtype=torch.bool)

    with torch.no_grad():
        original = model(
            market, news, news_mask, relation, asset_mask
        )["return_1d"]
        changed = market.clone()
        changed[:, 0] += 12.0
        updated = model(
            changed, news, news_mask, relation, asset_mask
        )["return_1d"]
    # With zero graph edges, changing Apple-like stock 0 does not
    # directly change Microsoft-like stock 1's prediction.
    assert torch.allclose(original[:, 1], updated[:, 1], atol=1e-5)
