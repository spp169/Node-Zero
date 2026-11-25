"""Build chronological multi-stock price-only inputs for NodeZero v3.

Does not use news. All news embeddings are ZERO and news_mask is FALSE.
Default excludes split windows. Optional validated split-adjusted OHLCV mode.
The selected currently-listed ticker universe has survivorship bias.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ['ret_1', 'ret_5', 'ret_10', 'ret_20', 'close_ma_5', 'close_ma_10',
            'close_ma_20', 'close_ma_30', 'open_close', 'high_close',
            'low_close', 'high_low', 'vol_ma_5', 'vol_ma_20', 'ret_std_5', 'ret_std_20']


def read_stock(path):
    df=pd.read_csv(path)
    df.columns=[c.strip().lower() for c in df.columns]
    expected={'date','open','high','low','close','volume'}
    missing=expected-set(df.columns)
    if missing: raise ValueError(f'{path}: missing {sorted(missing)}')
    df['date']=pd.to_datetime(df['date'],utc=True).dt.strftime('%Y-%m-%d')
    if df['date'].duplicated().any(): raise ValueError(f'{path}: duplicate dates')
    df=df.sort_values('date').set_index('date')
    cols=['open','high','low','close','volume']
    df[cols]=df[cols].apply(pd.to_numeric,errors='coerce')
    if not np.isfinite(df[cols].to_numpy(dtype=float)).all() or (df[['open','high','low','close']]<=0).any().any():
        raise ValueError(f'{path}: bad OHLC values')
    if (df['volume']<0).any():raise ValueError(f'{path}: negative volume')
    if 'stock splits' in df.columns:
        df['split']=pd.to_numeric(df['stock splits'],errors='coerce').fillna(0)
    else:
        # Without a split calendar we cannot verify safe lookback/target windows.
        raise ValueError(f'{path}: missing Stock Splits column; refusing to assume none')
    return df


def make_features(df):
    c=df['close']
    l=np.log(c)
    r=l.diff()
    v=df['volume'].astype(float).clip(lower=0)+1
    out=pd.DataFrame(index=df.index)
    for k in [1,5,10,20]:out[f'ret_{k}']=l.diff(k)
    for k in [5,10,20,30]:out[f'close_ma_{k}']=c/c.rolling(k).mean()-1
    out['open_close']=np.log(df['open']/c)
    out['high_close']=np.log(df['high']/c)
    out['low_close']=np.log(df['low']/c)
    out['high_low']=np.log(df['high']/df['low'])
    for k in [5,20]:out[f'vol_ma_{k}']=np.log(v/v.rolling(k).mean())
    for k in [5,20]:out[f'ret_std_{k}']=r.rolling(k).std()
    return out[FEATURES].to_numpy(dtype=np.float32)


def validate_split_adjustment(stocks, tickers, max_abs_log_jump=0.30):
    """Reject major split-day discontinuities before retaining split windows.

    This is a sanity check, NOT proof that all corporate actions are adjusted.
    """
    report = {}
    suspicious = []
    for ticker in tickers:
        df = stocks[ticker]
        report[ticker] = []
        for idx in np.flatnonzero(df['split'].to_numpy() != 0):
            event = {'date': str(df.index[idx]), 'ratio': float(df['split'].iloc[idx])}
            if idx == 0:
                suspicious.append((ticker, event['date'], 'missing previous bar'))
            else:
                jump = float(np.log(df['close'].iloc[idx] / df['close'].iloc[idx-1]))
                event['event_log_return'] = jump
                if not np.isfinite(jump) or abs(jump) > max_abs_log_jump:
                    suspicious.append((ticker, event['date'], f'large event log return {jump:.3f}'))
            report[ticker].append(event)
    if suspicious:
        raise ValueError('Possible unadjusted split prices; refusing to build. '+str(suspicious[:15]))
    return report


def build(input_dir,out_dir,tickers,window=30,train_end='2024-01-01',val_end='2025-01-01',test_end='2026-01-01',split_policy='exclude'):
    if split_policy not in ('exclude','validate-adjusted'):raise ValueError('invalid split policy')
    if not (train_end<val_end<test_end):raise ValueError('split dates must increase')
    if window<30:raise ValueError('window must be at least 30 for 30-session indicators')
    tickers=list(tickers)
    if not tickers or len(set(tickers))!=len(tickers):raise ValueError('tickers must be unique and nonempty')
    stocks={t:read_stock(Path(input_dir)/f'{t}.csv') for t in tickers}
    split_audit=(validate_split_adjustment(stocks,tickers) if split_policy=='validate-adjusted' else {})
    common=sorted(set.intersection(*(set(x.index) for x in stocks.values())))
    if not common:raise ValueError('no common dates')
    # All prediction targets and windows use each stock's own exact daily bar index;
    # require contiguous observations on the shared calendar to preserve 1/5-session meaning.
    feature={t:make_features(df) for t,df in stocks.items()}
    lookup={t:{d:i for i,d in enumerate(df.index)} for t,df in stocks.items()}
    pos={d:i for i,d in enumerate(common)}
    partitions={'train':[], 'val':[], 'test':[]}
    for day in common:
        if day<train_end:group='train';boundary=train_end
        elif day<val_end:group='val';boundary=val_end
        elif day<test_end:group='test';boundary=test_end
        else:continue
        k=pos[day]
        if k<window-1 or k+5>=len(common) or common[k+5]>=boundary:continue
        dates_window=common[k-window+1:k+6]
        xs=[]; refs=[];ret1=[];ret5=[]
        for t in tickers:
            df=stocks[t]; loc=lookup[t];idx=loc[day]
            # Enforce identical shared calendar across lookback and five future sessions.
            if [df.index[i] for i in range(idx-window+1,idx+6)]!=dates_window:break
            if split_policy=='exclude' and df['split'].iloc[idx-window+1:idx+6].ne(0).any():break
            w=feature[t][idx-window+1:idx+1]
            if not np.isfinite(w).all():break
            p=float(df['close'].iloc[idx]);p1=float(df['close'].iloc[idx+1]);p5=float(df['close'].iloc[idx+5]);
            xs.append(w);refs.append(p);ret1.append(np.log(p1/p));ret5.append(np.log(p5/p))
        if len(xs)==len(tickers):
            partitions[group].append((day,np.stack(xs),np.array(refs,np.float32),
                                      np.array(ret1,np.float32),np.array(ret5,np.float32)))
    for split,samples in partitions.items():
        if not samples:raise ValueError(f'No valid samples for {split}: verify coverage or split dates')
    alltrain=np.stack([r[1] for r in partitions['train']]);mean=alltrain.mean((0,1,2));std=alltrain.std((0,1,2));std=np.maximum(std,1e-6)
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'normalization.npz',mean=mean,std=std)
    S=len(tickers)
    info={'source':'user-supplied yfinance OHLCV','tickers':tickers,'features':FEATURES,
          'window':window,'horizons':[1,5], 'normalization':'train-only',
          'news':'masked zero placeholder; NOT news-aware','relation':'all-zero placeholder; NOT graph-aware',
          'split_boundaries':{'train_end_exclusive':train_end,'val_end_exclusive':val_end,'test_end_exclusive':test_end},
          'split_policy':split_policy, 'split_audit':split_audit,
          'warning':('Split-event price continuity checked, but full corporate-action adjustment remains unverified. '
                     'Survivorship bias and dividend omission remain.' if split_policy=='validate-adjusted'
                     else 'Split windows excluded. Survivorship bias and dividend omission remain.'),
          'splits':{}}
    for split,samples in partitions.items():
        x=(np.stack([r[1] for r in samples])-mean)/std
        d=np.array([r[0] for r in samples],dtype='datetime64[D]')
        n=len(samples)
        np.savez_compressed(out/f'{split}.npz',market=x.astype(np.float32),
                            news=np.zeros((n,S,1,768),dtype=np.float32),
                            news_mask=np.zeros((n,S,1),dtype=bool),
                            returns_1d=np.stack([r[3] for r in samples]),
                            returns_5d=np.stack([r[4] for r in samples]),
                            reference_close=np.stack([r[2] for r in samples]),
                            relation=np.zeros((S,S,3),dtype=np.float32),dates=d)
        info['splits'][split]={'samples':n,'start':str(d.min()),'end':str(d.max()),
                               'market_shape':[n,S,window,len(FEATURES)]}
        print(split,info['splits'][split],flush=True)
    (out/'ticker_map.json').write_text(json.dumps({str(i):t for i,t in enumerate(tickers)},indent=2))
    (out/'dataset_manifest.json').write_text(json.dumps(info,indent=2))
    return info


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prices',default='runs/v4_prices')
    p.add_argument('--out',default='data/processed/v4_multistock')
    p.add_argument('--tickers',nargs='+',default=None)
    p.add_argument('--window',type=int,default=30)
    p.add_argument('--split-policy',choices=['exclude','validate-adjusted'],default='exclude')
    p.add_argument('--train-end',default='2024-01-01')
    p.add_argument('--val-end',default='2025-01-01')
    p.add_argument('--test-end',default='2026-01-01')
    a=p.parse_args()
    manifest=Path(a.prices)/'download_manifest.json'
    if a.tickers is None:
        if not manifest.exists():p.error('missing download_manifest.json; pass --tickers explicitly')
        a.tickers=json.loads(manifest.read_text())['ticker_universe']
    build(a.prices,a.out,a.tickers,a.window,a.train_end,a.val_end,a.test_end,split_policy=a.split_policy)

if __name__=='__main__':main()
