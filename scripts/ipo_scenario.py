"""IPO comparable-based research screen (not a trading recommendation).

Input historical CSV columns: ipo_date,company,sector,offer_price,
first_trade_open,return_20d. Only observations with completed realized 20-day
outcomes may be used as comparables. No extrapolated nonexistent IPO price.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np

def screen(path,sector,min_comps=20,seed=42):
    if min_comps<5:raise ValueError('min_comps must be >= 5')
    with open(path,newline='') as f:
        rows=list(csv.DictReader(f))
    required={'ipo_date','company','sector','offer_price','first_trade_open','return_20d'}
    if not rows or not required.issubset(rows[0]):raise ValueError(f'CSV must contain {sorted(required)}')
    realized=[]
    for r in rows:
        if r['sector'].strip().lower()!=sector.lower(): continue
        offer=float(r['offer_price']);opening=float(r['first_trade_open']);ret=float(r['return_20d'])
        if offer<=0 or opening<=0 or not np.isfinite(ret) or ret<=-1:raise ValueError('Invalid historical IPO row')
        realized.append(ret)
    if len(realized)<min_comps:
        return {'sector':sector,'comparables':len(realized),'assessment':'INSUFFICIENT_EVIDENCE',
                'reason':f'Require at least {min_comps} realized comparable IPO outcomes'}
    a=np.array(realized);rng=np.random.default_rng(seed)
    means=rng.choice(a,size=(2000,len(a)),replace=True).mean(axis=1)
    low,high=np.quantile(means,[0.025,0.975])
    # Constrained decision label: screen only, not automatic BUY/SELL advice.
    label='HISTORICAL_COMPARABLES_FAVORABLE' if low>0.02 else 'INCONCLUSIVE_OR_UNFAVORABLE'
    return {'sector':sector,'comparables':len(a),'mean_20d_return':float(a.mean()),
            'bootstrap_95pct_mean_return_interval':[float(low),float(high)],'assessment':label,
            'caveat':'Historical sector comparisons are not an IPO valuation or forecast; pricing and prospectus required.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--historical-ipos',required=True);p.add_argument('--sector',required=True)
    p.add_argument('--out',default='runs/ipo_scenario.json');a=p.parse_args()
    result=screen(a.historical_ipos,a.sector)
    dest=Path(a.out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
