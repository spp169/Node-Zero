"""Exploratory 2022 portfolio backtest; predictions at close i, trade at OPEN i+1,
rebalance at OPEN i+2. Forecasts were trained on close/close returns, not open/open.

Caveats: membership is based on retrospective stock coverage/eligibility; possible
survivorship/look-ahead from eligibility masks. Not a production trading simulation.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def read_open(path):
    df=pd.read_csv(path,usecols=['Date','Open'])
    if df.Date.duplicated().any():raise ValueError(f'Duplicate dates: {path}')
    df.Date=pd.to_datetime(df.Date).dt.strftime('%Y-%m-%d')
    df.Open=pd.to_numeric(df.Open,errors='coerce')
    return df.set_index('Date').Open.to_dict()


def metrics(r, dates, annual=252):
    arr=np.array(r,dtype=float)
    wealth=np.cumprod(1+arr)
    peak=np.maximum.accumulate(np.r_[1.,wealth])[1:]
    vol=float(np.std(arr,ddof=1)) if len(arr)>1 else np.nan
    return dict(periods=len(arr),start=dates[0],end=dates[-1],
                total_return=float(wealth[-1]-1),
                annualized_return=float(wealth[-1]**(annual/len(arr))-1),
                annualized_volatility=float(vol*np.sqrt(annual)),
                sharpe_zero_rf=float(np.mean(arr)/vol*np.sqrt(annual)) if vol>0 else None,
                max_drawdown=float(np.min(wealth/peak-1)),ending_growth_of_one=float(wealth[-1]))


def run_backtest(pred_path,stock_root,etf_root,price_root,topk,bps,out,split):
    pred=pd.read_csv(pred_path)
    expected={'asof_date','ticker','predicted_1d_log_return'}
    if not expected.issubset(pred.columns):raise ValueError(f'Missing prediction fields {expected-set(pred.columns)}')
    if pred.duplicated(['asof_date','ticker']).any():raise ValueError('Duplicate stock-date forecast')
    if not np.isfinite(pred.predicted_1d_log_return).all():raise ValueError('Nonfinite predictions')
    meta=json.loads((Path(price_root)/'manifest.json').read_text())
    dates=np.load(Path(price_root)/'dates.npy').astype(str)
    split_index=np.load(Path(price_root)/f'{split}_indices.npy')
    split_dates=set(dates[split_index]);pos={d:k for k,d in enumerate(dates)}
    if set(pred.asof_date)-split_dates:
        raise ValueError(f'Predictions contain dates outside {split} split')
    etfs={t:read_open(Path(etf_root)/f'{t}.csv') for t in ('SPY','QQQ','VTI','VOO')}
    stocks={t:read_open(Path(stock_root)/f'{t}.csv') for t in meta['tickers']}
    predictions={d:grp for d,grp in pred.groupby('asof_date',sort=True)}
    strategy_names=[f'Top{topk}','EqualEligible','SPY','QQQ','VTI','VOO','Cash']
    daily={name:[] for name in strategy_names}
    rows=[]; prev_weights={name:{} for name in strategy_names}
    fees=bps/10000.
    for asof in sorted(predictions):
        i=pos[asof]
        if i+2>=len(dates):continue
        enter,exit_=dates[i+1],dates[i+2]
        # Do not silently compare different trading sessions for ETFs.
        if any(enter not in series or exit_ not in series for series in etfs.values()):
            raise ValueError(f'ETF benchmark missing open: {enter} -> {exit_}')
        etf_ret={t:etfs[t][exit_]/etfs[t][enter]-1 for t in etfs}
        if not all(np.isfinite(list(etf_ret.values()))) or any(etfs[t][enter]<=0 for t in etfs):
            raise ValueError(f'Bad ETF prices at {enter}')
        candidates=[]
        for item in predictions[asof].itertuples(index=False):
            tick=str(item.ticker);bars=stocks[tick]
            # Candidate selection uses only information from the as-of date.
            asof_open = bars.get(asof)
            if asof_open is None or not np.isfinite(asof_open) or asof_open <= 0:
                continue

            # Future prices are used only to evaluate executed returns.
            # Never silently eliminate a candidate using its future outcome.
            a,b = bars.get(enter),bars.get(exit_)
            if (a is None or b is None or
                not np.isfinite(a) or not np.isfinite(b) or
                a <= 0 or b <= 0):
                raise ValueError(
                    f'Missing execution price for {tick}: '
                    f'{asof} -> {enter} -> {exit_}. '
                    'Requires explicit missing-price handling.'
                )

            candidates.append(
                (tick,float(item.predicted_1d_log_return),float(b/a-1))
            )
        if len(candidates)<topk:raise ValueError(f'Too few tradeable assets on {asof}: {len(candidates)}')
        candidates.sort(key=lambda x:(-x[1],x[0]))
        selected=candidates[:topk]
        top_weights={s[0]:1/len(selected) for s in selected}
        equal_weights={s[0]:1/len(candidates) for s in candidates}
        returns={t:r for t,_,r in candidates}
        strategies={f'Top{topk}':top_weights,'EqualEligible':equal_weights,
                    **{t:{t:1.0} for t in etfs},'Cash':{}}
        returns.update(etf_ret)
        for name,target in strategies.items():
            prev=prev_weights[name]
            turnover=sum(abs(target.get(t,0)-prev.get(t,0)) for t in set(target)|set(prev))
            gross=sum(w*returns[t] for t,w in target.items())
            net=(1-fees*turnover)*(1+gross)-1
            if net<=-1:raise ValueError('Invalid portfolio return')
            daily[name].append(net)
            # Prev weights are marked-to-market at exit opening, for turnover next session.
            denom=1+gross
            prev_weights[name]={t:w*(1+returns[t])/denom for t,w in target.items()}
            rows.append(dict(strategy=name,asof_date=asof,entry_open=enter,exit_open=exit_,
                             gross_return=gross,turnover=turnover,fee_fraction=fees*turnover,
                             net_return=net,number_holdings=len(target),
                             tickers='|'.join(target.keys()) if name==f'Top{topk}' else ''))
    if not daily['SPY']:raise ValueError('No periods simulated')
    # Liquidate positions at the end of the backtest, applying exit transaction cost.
    for name in strategy_names:
        closing_turnover=sum(abs(v) for v in prev_weights[name].values())
        if closing_turnover:
            daily[name][-1]=(1+daily[name][-1])*(1-fees*closing_turnover)-1
            for row in reversed(rows):
                if row['strategy']==name:
                    row['net_return']=daily[name][-1]
                    row['turnover']+=closing_turnover
                    row['fee_fraction']+=fees*closing_turnover
                    break
    output=Path(out);output.mkdir(parents=True,exist_ok=True)
    date_arr=[d for d in sorted(predictions) if d in set(r['asof_date'] for r in rows if r['strategy']=='SPY')]
    assert all(len(v)==len(date_arr) for v in daily.values())
    report={name:metrics(daily[name],date_arr) for name in strategy_names}
    (output/'summary.json').write_text(json.dumps(dict(predictions=str(pred_path),top_k=topk,
        transaction_cost_bps_one_way=bps,execution='asof close signal -> next open entry -> following open exit',
        caveats=[f'{split} research backtest only','future-data stock eligibility in original V6 dataset','close-close labels differ from open-open trading horizon','fixed 2026 stock list has survivorship bias'],
        results=report),indent=2))
    pd.DataFrame(rows).to_csv(output/'daily_trades.csv',index=False)
    curves=pd.DataFrame({'asof_date':date_arr})
    for name in strategy_names:curves[name]=np.cumprod(1+np.array(daily[name]))
    curves.to_csv(output/'equity_curves.csv',index=False)
    print(f'PERIODS={len(date_arr)} ASOF {date_arr[0]} .. {date_arr[-1]} ONE-WAY COST {bps} bps')
    for name in strategy_names:
        item=report[name]
        print(f'{name:<17} total={item["total_return"]:+.2%} drawdown={item["max_drawdown"]:.2%} sharpe={item["sharpe_zero_rf"]}')
    print('SAVED',output)
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',required=True)
    p.add_argument('--split',choices=('val','test'),required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--stock-root',default='data/raw/market_v6')
    p.add_argument('--etf-root',default='data/raw/etfs_v6')
    p.add_argument('--price-root',default='data/processed/v6_price_only')
    p.add_argument('--top-k',type=int,default=10)
    p.add_argument('--cost-bps',type=float,default=10)
    args=p.parse_args()
    if args.top_k<1 or args.cost_bps<0:raise ValueError('Invalid settings')
    run_backtest(args.predictions,args.stock_root,args.etf_root,args.price_root,args.top_k,args.cost_bps,args.out,args.split)

if __name__=='__main__':main()
