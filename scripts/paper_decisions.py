"""Turn CURRENT, dated model forecasts into proposed paper orders.

Never executes trades. Forecasts must be produced from a current point-in-time
inference pipeline; old validation CSV must NOT be used as a live signal.
"""
import argparse,csv,json
from pathlib import Path
from datetime import date,datetime,timezone


def generate(forecast_csv,quote_csv,out,asof=None,starting_cash=10000.,max_weight=.4,
             buy_threshold=.01,sell_threshold=-.01):
    if starting_cash<=0 or not 0<max_weight<=1:raise ValueError('Invalid portfolio limits')
    today=(asof or date.today().isoformat())
    forecasts=list(csv.DictReader(open(forecast_csv,newline='')))
    quotes=list(csv.DictReader(open(quote_csv,newline='')))
    if not forecasts or not quotes:raise ValueError('Empty forecasts or quotes')
    f={}
    for row in forecasts:
        if row['asof_date']!=today:
            raise ValueError(f"Rejecting stale/forward forecast asof={row['asof_date']}; expected {today}")
        sym=row['ticker'].upper();v=float(row['pred_return_1d'])
        if sym in f:raise ValueError(f'Duplicate forecast {sym}')
        f[sym]=v
    q={}
    for row in quotes:
        sym=row['ticker'].upper()
        stamp=datetime.fromisoformat(row['provider_bar_timestamp'].replace('Z','+00:00'))
        if stamp.date().isoformat()!=today:
            raise ValueError(f'Rejecting quote bar from {stamp.date()} for {sym} (today={today})')
        price=float(row['price'])
        if price<=0:raise ValueError('Bad quote price')
        if sym in q:raise ValueError(f'Duplicate quote {sym}')
        q[sym]=price
    if set(q)!=set(f):raise ValueError('Quotes and forecasts must cover same tickers')
    # Proposed target allocations from AFTER-CLOSE analysis, not executable fills.
    qualified=sorted((s for s,r in f.items() if r>=buy_threshold),key=lambda s:f[s],reverse=True)
    weights={s:0. for s in f}; remaining=1.
    for s in qualified:
        w=min(max_weight,remaining)
        weights[s]=w;remaining-=w
        if remaining<=1e-9:break
    proposals=[]
    for s in sorted(f):
        target_dollars=weights[s]*starting_cash
        proposals.append({'ticker':s,'asof_date':today,'mark_price':q[s],
           'forecast_log_return_1d':f[s], 'target_weight':weights[s],
           'target_notional_usd':round(target_dollars,2),
           'action':'PAPER_BUY_CANDIDATE' if weights[s]>0 else ('PAPER_AVOID_OR_EXIT' if f[s]<=sell_threshold else 'PAPER_HOLD_CASH'),
           'execution_status':'NOT_SUBMITTED',
           'warning':'No broker access; current close cannot be filled retroactively'})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps({'created_at_utc':datetime.now(timezone.utc).isoformat(),
      'asof_date':today,'starting_cash':starting_cash,'estimated_cash_weight':remaining,
      'paper_order_intents':proposals},indent=2))
    print(f'Wrote {len(proposals)} UNEXECUTED paper proposals to {out}')
    return proposals

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--forecasts',required=True);ap.add_argument('--quotes',required=True)
    ap.add_argument('--out',default='runs/live/paper_proposals.json')
    ap.add_argument('--asof',default=None,help='YYYY-MM-DD; testing override only')
    ap.add_argument('--starting-cash',type=float,default=10000)
    ap.add_argument('--max-weight',type=float,default=.4)
    a=ap.parse_args();generate(a.forecasts,a.quotes,a.out,a.asof,a.starting_cash,a.max_weight)
