"""Numerical price forecast conversion. Supports arbitrary positive adjusted reference price.
Always pair price basis with prediction timestamp and corporate actions.
"""
import torch

def log_returns_to_prices(last_price, predicted_log_returns):
    """P(t+h) = P(t) exp(predicted_log_return). Tensors broadcast."""
    p = torch.as_tensor(last_price)
    r = torch.as_tensor(predicted_log_returns, device=p.device, dtype=p.dtype)
    if not torch.isfinite(p).all() or not (p > 0).all():
        raise ValueError('Reference prices must be finite and positive')
    if not torch.isfinite(r).all():
        raise ValueError('Returns must be finite')
    return p * r.exp()

def prediction_prices(model_output, last_adjusted_close):
    return {
        'price_1d': log_returns_to_prices(last_adjusted_close, model_output['return_1d']),
        'price_5d': log_returns_to_prices(last_adjusted_close, model_output['return_5d']),
    }
