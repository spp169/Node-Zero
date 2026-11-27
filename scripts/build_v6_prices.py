"""Create IPO-aware on-disk price dataset for V6 without dense sliding windows.

Outputs .npy arrays (lazy memory mapping) and split-date indexes. News intentionally
absent in this phase; this is a PRICE-ONLY BASELINE, not a multimodal experiment.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ['ret_1','ret_5','ret_10','ret_20','close_ma_5','close_ma_10',
            'close_ma_20','close_ma_30','open_close','high_close','low_close',
            'high_low','vol_ma_5','vol_ma_20','ret_std_5','ret_std_20']


def features(df):
    c=df['Close'].astype(float)
    l=np.log(c)
    r=l.diff()
    v=df['Volume'].astype(float).clip(lower=0)+1
    x=pd.DataFrame(index=df.index)
    for k in (1,5,10,20):x[f'ret_{k}']=l.diff(k)
    for k in (5,10,20,30):x[f'close_ma_{k}']=c/c.rolling(k).mean()-1
    x['open_close']=np.log(df['Open']/c)
    x['high_close']=np.log(df['High']/c)
    x['low_close']=np.log(df['Low']/c)
    x['high_low']=np.log(df['High']/df['Low'])
    for k in (5,20):x[f'vol_ma_{k}']=np.log(v/v.rolling(k).mean())
    for k in (5,20):x[f'ret_std_{k}']=r.rolling(k).std()
    return x[FEATURES].to_numpy(dtype=np.float32)


def build(args):
    source=Path(args.prices)
    output=Path(args.out)
    output.mkdir(parents=True,exist_ok=True)
    paths=sorted(source.glob('*.csv'))
    if len(paths)<2:raise ValueError(f'Insufficient market CSVs in {source}')
    if not (args.train_end<args.val_end<args.test_end):raise ValueError('Split boundaries must increase')
    # AAPL is a US exchange calendar proxy; all included stocks must have bars on these dates.
    ref=pd.read_csv(source/'AAPL.csv')
    calendar=pd.to_datetime(ref['Date']).to_numpy(dtype='datetime64[D]')
    if not np.all(calendar[1:]>calendar[:-1]):raise ValueError('AAPL dates not strictly increasing')
    dates_as_str=calendar.astype(str).tolist()
    pos={d:i for i,d in enumerate(dates_as_str)}
    d=len(calendar); s=len(paths); f=len(FEATURES)
    raw=np.full((d,s,f),np.nan,dtype=np.float32)
    close=np.full((d,s),np.nan,dtype=np.float32)
    exists=np.zeros((d,s),dtype=bool)
    tickers=[]
    for j,path in enumerate(paths):
        ticker=path.stem;tickers.append(ticker)
        df=pd.read_csv(path)
        req={'Date','Open','High','Low','Close','Volume'}
        if not req.issubset(df.columns):raise ValueError(f'{ticker}: missing {req-set(df.columns)}')
        if df['Date'].duplicated().any():raise ValueError(f'{ticker}: duplicate days')
        df['Date']=pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')
        df=df.sort_values('Date').reset_index(drop=True)
        vals=df[['Open','High','Low','Close','Volume']].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals[:,:4]<=0).any() or (vals[:,4]<0).any():
            raise ValueError(f'{ticker}: bad market rows')
        feat=features(df)
        for k,day in enumerate(df['Date']):
            i=pos.get(day)
            if i is None:continue
            exists[i,j]=True
            close[i,j]=np.float32(df['Close'].iloc[k])
            raw[i,j]=feat[k]
    print('Read',s,'tickers,',d,'calendar sessions',flush=True)
    # Mask requires continuous observations and finite indicators for the whole lookback.
    good_bar=exists & np.isfinite(raw).all(axis=-1)
    invalid=(~good_bar).astype(np.int32)
    prefix=np.concatenate([np.zeros((1,s),dtype=np.int32),np.cumsum(invalid,axis=0)],axis=0)
    valid_window=np.zeros((d,s),dtype=bool)
    w=args.window
    for i in range(w-1,d):
        valid_window[i]=(prefix[i+1]-prefix[i+1-w])==0
    y1=np.zeros((d,s),dtype=np.float32)
    y5=np.zeros((d,s),dtype=np.float32)
    reference=np.ones((d,s),dtype=np.float32)
    eligible=np.zeros((d,s),dtype=bool)
    for i in range(w-1,d-5):
        # Next sessions must exist; do not bridge delistings, missing bars, or IPO boundaries.
        full=exists[i:i+6].all(axis=0)
        current=close[i]; next1=close[i+1];next5=close[i+5]
        full &= np.isfinite(current)&np.isfinite(next1)&np.isfinite(next5)
        full &= (current>0)&(next1>0)&(next5>0)
        valid=valid_window[i]&full
        eligible[i]=valid
        y1[i,valid]=np.log(next1[valid]/current[valid])
        y5[i,valid]=np.log(next5[valid]/current[valid])
        reference[i,valid]=current[valid]
    boundaries=[('train','2010-01-01',args.train_end),('val',args.train_end,args.val_end),
                ('test',args.val_end,args.test_end)]
    split_indices={}
    for name,start,end in boundaries:
        dates=calendar.astype('datetime64[D]')
        ix=np.flatnonzero((dates>=np.datetime64(start)) & (dates<np.datetime64(end)))
        # Preserve targets inside split. Sessions that end before exclusive boundary only.
        ix=ix[ix+5<d]
        ix=ix[dates[ix+5]<np.datetime64(end)]
        ix=ix[eligible[ix].any(axis=1)]
        if not len(ix):raise ValueError(f'No valid {name} samples')
        np.save(output/f'{name}_indices.npy',ix.astype(np.int32))
        split_indices[name]=ix
        print(name,'sessions=',len(ix),'valid_stock_targets=',int(eligible[ix].sum()),
              'first=',str(calendar[ix[0]]),'last=',str(calendar[ix[-1]]),flush=True)
    # Fit normalization only to historical features available during the TRAIN period,
    # with every feature observation individually finite. No future label/data used.
    train_days=calendar<np.datetime64(args.train_end)
    good=good_bar & train_days[:,None]
    flat=raw[good]
    mean=flat.mean(axis=0,dtype=np.float64).astype(np.float32)
    std=np.maximum(flat.std(axis=0,dtype=np.float64).astype(np.float32),1e-6)
    normalized=np.where(np.isfinite(raw),(raw-mean)/std,0).astype(np.float32)
    # Train-only normalization means unknown/pre-IPO histories are exactly zero.
    normalized[~good_bar]=0
    np.save(output/'features.npy',normalized)
    np.save(output/'eligible.npy',eligible)
    np.save(output/'returns_1d.npy',y1)
    np.save(output/'returns_5d.npy',y5)
    np.save(output/'reference_close.npy',reference)
    np.save(output/'dates.npy',calendar)
    np.savez(output/'normalization.npz',mean=mean,std=std)
    # Explicit placeholder; no claim of constructing a company-relationship graph.
    np.save(output/'relation.npy',np.zeros((s,s,3),dtype=np.float32))
    meta={'schema':'v6_price_only_lazy_v1','tickers':tickers,'features':FEATURES,
          'window':w,'train_end':args.train_end,'val_end':args.val_end,
          'test_end':args.test_end,'source':str(source),'samples':{k:len(v) for k,v in split_indices.items()},
          'warning':'PRICE ONLY. News and relation graph are not yet included. Current ticker list has survivorship bias. Adjusted OHLCV is not a complete corporate action audit. AAPL sessions are the reference calendar.'}
    (output/'manifest.json').write_text(json.dumps(meta,indent=2))
    print('V6 PRICE-ONLY DATASET COMPLETE',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prices',default='data/raw/market_v6')
    ap.add_argument('--out',default='data/processed/v6_price_only')
    ap.add_argument('--window',type=int,default=120)
    ap.add_argument('--train-end',default='2022-01-01')
    ap.add_argument('--val-end',default='2023-01-01')
    ap.add_argument('--test-end',default='2024-01-01')
    a=ap.parse_args()
    if a.window<30:ap.error('window must be >=30')
    build(a)
