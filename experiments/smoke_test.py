"""Synthetic wiring test only. Does not measure financial forecasting quality."""
import argparse
from dataclasses import asdict
from pathlib import Path
import torch
from torch import nn
from models.model import MarketTransformer, ModelConfig, movement_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--full', action='store_true', help='Use proposal-sized market encoder')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--output', default='outputs/synthetic_checkpoint.pt')
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    config = ModelConfig() if args.full else ModelConfig(width=32, heads=4, layers=1, dropout=0.0)
    model = MarketTransformer(config).to(args.device)
    market = torch.randn(8, config.window, config.features, device=args.device)
    labels = movement_labels(torch.tensor(
        [-0.02, -0.005, 0.0, 0.0055, 0.02], dtype=torch.float64
    ))
    assert labels.tolist() == [0, 1, 1, 1, 2]
    # Arbitrary synthetic labels are intentional; do not report accuracy from this test.
    target = torch.arange(8, device=args.device) % 3
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = model.head.weight.detach().clone()
    model.train()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        logits = model(market)
        assert logits.shape == (8, 3)
        loss = nn.functional.cross_entropy(logits, target)
        assert torch.isfinite(loss).item()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all().item()
                   for p in model.parameters())
        optimizer.step()
    assert not torch.equal(before, model.head.weight)
    model.eval()
    with torch.inference_mode():
        reference = model(market)
        probabilities = reference.softmax(-1)
        assert torch.allclose(probabilities.sum(-1), torch.ones(8, device=args.device))
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'config': asdict(config), 'model': model.state_dict(),
                'synthetic_only': True}, path)
    saved = torch.load(path, map_location=args.device, weights_only=True)
    restored = MarketTransformer(ModelConfig(**saved['config'])).to(args.device)
    restored.load_state_dict(saved['model'])
    restored.eval()
    with torch.inference_mode():
        assert torch.allclose(reference, restored(market), atol=1e-6, rtol=1e-5)
    print('PASS: forward, finite gradients, parameter update, probabilities, checkpoint reload')
    print('SYNTHETIC DATA ONLY. No financial performance has been evaluated.')
    print(f'Checkpoint: {path}')


if __name__ == '__main__':
    main()
