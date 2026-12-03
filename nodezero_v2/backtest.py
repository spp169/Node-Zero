"""Illustrative close-to-NEXT-open execution simulator.
Inputs MUST be aligned: signal[t] known by close[t], tradable return[t] is
next_open[t] to next_open[t+1]. Same timing for benchmark. No future prices in signals.
"""
import numpy as np


def simulate_long_only(scores, asset_returns, benchmark_returns,
                       top_k=3, cost_bps=10, max_weight=0.4):
    scores = np.asarray(scores,dtype=float)
    r = np.asarray(asset_returns,dtype=float)
    benchmark = np.asarray(benchmark_returns,dtype=float)
    if scores.shape != r.shape or scores.ndim != 2 or benchmark.shape != (r.shape[0],):
        raise ValueError('Expected scores and returns [dates,assets], benchmark [dates]')
    if not (1 <= top_k <= scores.shape[1]) or cost_bps < 0 or not (0 < max_weight <= 1):
        raise ValueError('Invalid strategy settings')
    if not np.isfinite(r).all() or not np.isfinite(benchmark).all() or (r <= -1).any() or (benchmark <= -1).any():
        raise ValueError('Missing or impossible return observations')
    if np.any(np.isfinite(scores).sum(axis=1) == 0):
        raise ValueError('No signals on a rebalance day')
    wprev = np.zeros(scores.shape[1]); equity=1.0; bequity=1.0
    records=[]
    for t in range(r.shape[0]):
        eligible = np.flatnonzero(np.isfinite(scores[t]) & (scores[t]>0))
        chosen = eligible[np.argsort(scores[t,eligible])[-top_k:]]
        weights = np.zeros(scores.shape[1])
        if len(chosen):
            if len(chosen)*max_weight < 1-1e-12:
                raise ValueError('max_weight too small to fully invest selected assets')
            weights[chosen]=1/len(chosen)
        if np.any(weights>max_weight+1e-12):
            raise ValueError('Selected portfolio violates max_weight')
        # Includes cash-to-stock and stock-to-cash turnover. Drift prior holdings
        # after realized returns so costs are charged on actual rebalancing.
        turnover = np.abs(weights-wprev).sum()
        fee = turnover*cost_bps/10000.0
        gross = float(weights @ r[t]); net = gross-fee
        if net <= -1:
            raise ValueError('Portfolio is insolvent')
        equity *= 1+net; bequity *= 1+benchmark[t]
        records.append((net,gross,turnover,fee,equity,bequity))
        portfolio_value = 1+gross
        wprev = weights*(1+r[t])/portfolio_value if portfolio_value>0 else np.zeros_like(weights)
    keys=['net_return','gross_return','turnover','cost','equity','benchmark_equity']
    return {key:np.array([row[i] for row in records]) for i,key in enumerate(keys)}


def metrics(portfolio_returns,benchmark_returns,annualization=252):
    r=np.asarray(portfolio_returns,dtype=float); b=np.asarray(benchmark_returns,dtype=float)
    if r.ndim!=1 or r.shape!=b.shape or len(r)<2 or not np.isfinite(r).all() or not np.isfinite(b).all():
        raise ValueError('Need two or more finite matched returns')
    if (r<=-1).any() or (b<=-1).any(): raise ValueError('Return <= -100%')
    equity=np.cumprod(1+r); bench=np.cumprod(1+b)
    peaks=np.maximum.accumulate(np.r_[1.0,equity])[1:]
    volatility=r.std(ddof=1)*np.sqrt(annualization)
    return {'total_return':float(equity[-1]-1),
            'benchmark_total_return':float(bench[-1]-1),
            'excess_total_return':float(equity[-1]-bench[-1]),
            'annualized_sharpe_zero_rf':float(r.mean()/r.std(ddof=1)*np.sqrt(annualization)) if r.std(ddof=1)>0 else float('nan'),
            'annualized_volatility':float(volatility),
            'max_drawdown':float((equity/peaks-1).min())}
