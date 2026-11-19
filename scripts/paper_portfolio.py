"""Research-only daily paper portfolio. No broker calls, no orders sent.
Signal at close[t], fill at OPEN[t+1], liquidate/mark at OPEN[t+2].
Overlapping daily strategies are approximated by rebalancing at each next open.
Scores were generated from historical close-known information at t.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from nodezero_v2.backtest import simulate_long_only,metrics
from scripts.prepare_exp011_prices import load_prices

def load_opens(path):
    return load_prices(path,'Open')

def build(predictions,history,spy_path,out,cost_bps=10,top_k=1,max_weight=1.0):
    rows=list(csv.DictReader(open(predictions,newline='')))
    if not rows:raise ValueError('No predictions')
    by_date={};symbols=set()
    for r in rows:
        day=r['asof_date'];sym=r['ticker'];symbols.add(sym)
        if (day,sym) in {(d,s) for d,v in by_date.items() for s in v}:
            raise ValueError(f'Duplicate signal {day} {sym}')
        by_date.setdefault(day,{})[sym]=float(r['pred_return_1d'])
    symbols=sorted(symbols);dates=sorted(by_date)
    history=Path(history)
    bars={s:load_opens(history/f'{s}.csv') for s in symbols}
    spy=load_opens(spy_path)
    # SPY provides a common market trading-session calendar and excludes missing holidays.
    trading_days=sorted(spy)
    pos={d:i for i,d in enumerate(trading_days)}
    scores=[];asset_r=[];bench_r=[];used=[]
    for d in dates:
        if d not in pos or pos[d]+2 >= len(trading_days):continue
        start,end=trading_days[pos[d]+1:pos[d]+3]
        if set(by_date[d])!=set(symbols):raise ValueError(f'Missing asset prediction on {d}')
        if any(start not in bars[s] or end not in bars[s] for s in symbols):
            raise ValueError(f'Missing executable opening prices after {d}')
        used.append(d)
        scores.append([by_date[d][s] for s in symbols])
        asset_r.append([bars[s][end]/bars[s][start]-1 for s in symbols])
        bench_r.append(spy[end]/spy[start]-1)
    if len(used)<2: raise ValueError('Not enough dates with SPY/asset next-open prices')
    result=simulate_long_only(np.array(scores),np.array(asset_r),np.array(bench_r),
        top_k=top_k,cost_bps=cost_bps,max_weight=max_weight)
    m=metrics(result['net_return'],np.array(bench_r))
    output=Path(out);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['asof_date','portfolio_equity','spy_equity','net_return','turnover'])
        for i,d in enumerate(used):w.writerow([d,result['equity'][i],result['benchmark_equity'][i],result['net_return'][i],result['turnover'][i]])
    (output.parent/(output.stem+'_metrics.json')).write_text(json.dumps(m,indent=2))
    print(json.dumps(m,indent=2));return m

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--predictions',required=True)
    ap.add_argument('--history',required=True);ap.add_argument('--spy',required=True)
    ap.add_argument('--out',default='runs/real_forecasts/val_equity.csv')
    ap.add_argument('--top-k',type=int,default=1);ap.add_argument('--cost-bps',type=float,default=10)
    a=ap.parse_args();build(a.predictions,a.history,a.spy,a.out,a.cost_bps,a.top_k)
