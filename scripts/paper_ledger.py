"""Historical paper-only next-open execution simulator, no brokerage/API trading.
Signals known at close(d), trading at open(next session), EOD mark at close(next session).
Fractional shares, fixed bps cost, long-only, uninvested cash, SPY buy/hold benchmark.
Not a walk-forward strategy unless signals are genuinely out-of-sample.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path


def read_bars(path):
    bars = {}
    with open(path, newline='', encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            date = (row.get('Date') or row.get('date') or '')[:10]
            if not date:
                raise ValueError(f'{path}: missing date')
            try:
                opening, closing = float(row.get('Open', row.get('open'))), float(row.get('Close', row.get('close')))
            except (KeyError, ValueError) as e:
                raise ValueError(f'{path}: missing or invalid Open/Close on {date}') from e
            if not all(math.isfinite(x) and x > 0 for x in (opening, closing)) or date in bars:
                raise ValueError(f'{path}: duplicate date or invalid price {date}')
            bars[date] = {'open': opening, 'close': closing}
    return bars


def read_signals(path):
    signals = defaultdict(dict)
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            day, ticker = r['asof_date'], r['ticker'].upper()
            score = float(r['pred_return_1d'])
            if ticker in signals[day] or not math.isfinite(score):
                raise ValueError(f'Duplicate or nonfinite signal for {ticker} {day}')
            signals[day][ticker] = score
    if not signals:
        raise ValueError('No signals provided')
    tickers = sorted(set().union(*[set(v) for v in signals.values()]))
    for day, value in signals.items():
        if set(value) != set(tickers):
            raise ValueError(f'Incomplete signals on {day}')
    return dict(signals), tickers


def run(predictions, history, spy_path, out_dir, initial_cash=10000.0,
        top_k=1, max_weight=0.7, buy_threshold=0.0, cost_bps=10.0):
    if not (initial_cash > 0 and math.isfinite(initial_cash) and top_k >= 1 and
            0 < max_weight <= 1 and cost_bps >= 0 and math.isfinite(cost_bps)):
        raise ValueError('Invalid portfolio settings')
    signals, tickers = read_signals(predictions)
    bars = {t: read_bars(Path(history)/f'{t}.csv') for t in tickers}
    spy = read_bars(spy_path)
    sessions = sorted(spy)
    pos = {d:i for i,d in enumerate(sessions)}
    holdings = {t:0.0 for t in tickers}
    cash = float(initial_cash)
    trade_rows = []
    daily_rows = []
    bench_shares = None
    previous_equity = initial_cash
    last_trade_day = ''
    for asof in sorted(signals):
        if asof not in pos or pos[asof] + 1 >= len(sessions):
            raise ValueError(f'No next SPY session after signal {asof}')
        day = sessions[pos[asof]+1]
        if day <= last_trade_day:
            raise ValueError('Multiple forecasts mapped to same or previous execution day')
        last_trade_day = day
        for t in tickers:
            if day not in bars[t]:
                raise ValueError(f'{t} lacks {day} bar')
        opening = {t:bars[t][day]['open'] for t in tickers}
        closing = {t:bars[t][day]['close'] for t in tickers}
        equity_open = cash + sum(holdings[t]*opening[t] for t in tickers)
        # Buy only positively forecast stocks; cap per-stock allocation and preserve residual cash.
        eligible = sorted((t for t in tickers if signals[asof][t] > buy_threshold),
                          key=lambda t: (-signals[asof][t], t))[:top_k]
        target_weights = {t:(min(max_weight,1.0/len(eligible)) if t in eligible else 0.0)
                          for t in tickers}
        if sum(target_weights.values()) > 1.000001:
            raise ValueError('Target weights exceed 100%')
        # Sell first, avoiding negative cash. Transaction cost on traded notional.
        for t in tickers:
            desired = equity_open*target_weights[t]/opening[t]
            if holdings[t] > desired + 1e-10:
                shares = holdings[t]-desired
                gross = shares*opening[t]
                fee = gross*cost_bps/10000
                holdings[t] -= shares
                cash += gross-fee
                trade_rows.append({'signal_date':asof,'execution_date':day,'ticker':t,'action':'SELL',
                    'shares':shares,'execution_price':opening[t],'notional':gross,'cost':fee,'cash_after':cash})
        for t in eligible:
            desired = equity_open*target_weights[t]/opening[t]
            shares = max(0.0,desired-holdings[t])
            # Buys are limited to cash available inclusive of fees.
            shares = min(shares,cash/(opening[t]*(1+cost_bps/10000)))
            if shares > 1e-10:
                gross = shares*opening[t]
                fee = gross*cost_bps/10000
                holdings[t] += shares
                cash -= gross+fee
                trade_rows.append({'signal_date':asof,'execution_date':day,'ticker':t,'action':'BUY',
                    'shares':shares,'execution_price':opening[t],'notional':gross,'cost':fee,'cash_after':cash})
        if cash < -1e-6:
            raise AssertionError('Paper simulator spent more cash than available')
        cash = max(0.0,cash)
        value = cash+sum(holdings[t]*closing[t] for t in tickers)
        if bench_shares is None:
            bench_shares = initial_cash/spy[day]['open']
        bench_value = bench_shares*spy[day]['close']
        row = {'signal_date':asof,'execution_date':day,'initial_cash':initial_cash,'cash_eod':cash,
               'portfolio_eod':value,'spy_buyhold_eod':bench_value,
               'daily_return':value/previous_equity-1,'cumulative_return':value/initial_cash-1,
               'spy_cumulative_return':bench_value/initial_cash-1}
        for t in tickers:
            row[f'{t}_shares']=holdings[t]
            row[f'{t}_market_value']=holdings[t]*closing[t]
            row[f'{t}_target_weight']=target_weights[t]
            row[f'{t}_forecast_return_1d']=signals[asof][t]
        daily_rows.append(row)
        previous_equity = value
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    def write(path,rows,fields):
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader();w.writerows(rows)
    write(out_dir/'daily_portfolio.csv',daily_rows,list(daily_rows[0]))
    fields=['signal_date','execution_date','ticker','action','shares','execution_price','notional','cost','cash_after']
    write(out_dir/'trades.csv',trade_rows,fields)
    summary={'initial_cash':initial_cash,'ending_portfolio_value':daily_rows[-1]['portfolio_eod'],
       'ending_spy_value':daily_rows[-1]['spy_buyhold_eod'],
       'portfolio_return_pct':100*daily_rows[-1]['cumulative_return'],
       'spy_return_pct':100*daily_rows[-1]['spy_cumulative_return'],
       'trades':len(trade_rows),'days':len(daily_rows),'execution':'signal after close / next session open',
       'paper_only':True,'note':'Historical model signals, NOT live trades or proven profitability'}
    (out_dir/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return summary

if __name__ == '__main__':
    p=argparse.ArgumentParser(description='Historical paper-only portfolio ledger')
    p.add_argument('--predictions',required=True)
    p.add_argument('--history',required=True)
    p.add_argument('--spy',required=True)
    p.add_argument('--out-dir',default='runs/paper_ledger')
    p.add_argument('--initial-cash',type=float,default=10000)
    p.add_argument('--top-k',type=int,default=1)
    p.add_argument('--max-weight',type=float,default=.7)
    p.add_argument('--buy-threshold',type=float,default=0)
    p.add_argument('--cost-bps',type=float,default=10)
    a=p.parse_args()
    run(a.predictions,a.history,a.spy,a.out_dir,a.initial_cash,a.top_k,a.max_weight,a.buy_threshold,a.cost_bps)
