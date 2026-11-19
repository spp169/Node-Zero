"""Build real numerical targets from old Experiment 011 tensors + historical CSV.

No test labels are read for model training. Each split drops its final 5 trading
sessions, ensuring the 5-session target NEVER crosses a split boundary.
Data is grouped by date, with all configured symbols required at every date.
"""
import argparse
import csv
from pathlib import Path
import numpy as np

SPLITS = ('train','val','test')

def load_prices(path, price_col='Close'):
    """Uses raw close consistently for both label and reference; expects CSV daily bars."""
    out={}
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        cols = reader.fieldnames or []
        date_key=next((x for x in cols if x.lower().strip() in ('date','datetime','timestamp')),None)
        val_key=next((x for x in cols if x.lower().strip()==price_col.lower()),None)
        if not date_key or not val_key:
            raise ValueError(f'{path}: expected Date and {price_col}; actual columns {cols}')
        for row in reader:
            date=row[date_key].strip()[:10]
            if date.lower() in ('date','') or row[val_key].strip().lower() in ('close',''):
                continue
            try: p=float(row[val_key].replace(',',''))
            except ValueError: raise ValueError(f'Invalid price on {date} in {path}')
            if not np.isfinite(p) or p<=0: raise ValueError(f'Invalid price {p} on {date}')
            if date in out: raise ValueError(f'Duplicate trading date {date} in {path}')
            out[date]=p
    if not out: raise ValueError(f'No prices found in {path}')
    return out

def convert(old_base, history, out_dir, tickers=('AAPL','MSFT'), price_col='Close', stock_ids=(0,1)):
    old_base=Path(old_base);history=Path(history);out_dir=Path(out_dir)
    tickers=tuple(tickers)
    if len(tickers)<2 or len(set(tickers))!=len(tickers):
        raise ValueError('Expected at least two unique tickers')
    if len(stock_ids)!=len(tickers) or len(set(stock_ids))!=len(stock_ids):
        raise ValueError('Provide one unique integer stock ID for each ticker')
    id_to_ticker={str(int(stock_id)):ticker for stock_id,ticker in zip(stock_ids,tickers)}
    prices={s:load_prices(history/f'{s}.csv',price_col) for s in tickers}
    out_dir.mkdir(parents=True,exist_ok=True)
    summary={}
    for split in SPLITS:
        src=old_base/f'multimodal_{split}_normalized.npz'
        with np.load(src,allow_pickle=False) as z:
            required={'market','news','news_mask','dates','stocks'}
            if missing:=required-set(z.files): raise ValueError(f'{src}: missing {missing}')
            arrays={k:z[k].copy() for k in required}
        dates=arrays['dates'].astype('datetime64[D]').astype(str)
        raw_symbols=arrays['stocks'].astype(str)
        # Experiment 011 uses integer stock IDs: 0=AAPL and 1=MSFT.
        # Retain support for earlier fixtures that already store ticker names.
        symbols=np.array([id_to_ticker.get(s, s) for s in raw_symbols])
        unexpected=set(symbols)-set(tickers)
        if unexpected:
            raise ValueError(f'Split {split}: unknown stock IDs/tickers {sorted(unexpected)}; check --stock-ids')
        market,news,mask=(arrays[k] for k in ('market','news','news_mask'))
        if market.ndim!=3 or news.ndim!=3 or mask.shape!=news.shape[:2]:
            raise ValueError(f'Unexpected legacy array shapes: {market.shape} {news.shape} {mask.shape}')
        grouped={}
        for i,(date,symbol) in enumerate(zip(dates,symbols)):
            if symbol not in tickers: continue
            key=(date,symbol)
            if key in grouped:raise ValueError(f'Duplicate stock/date sample: {key}')
            grouped[key]=i
        common_dates=sorted({d for d,s in grouped if s==tickers[0]})
        # All configured tickers must have a row, otherwise fail instead of silently padding.
        for date in common_dates:
            if not all((date,s) in grouped for s in tickers):
                raise ValueError(f'Missing ticker in split {split} for {date}')
        if len(common_dates)<7: raise ValueError(f'Split {split}: not enough dates for 5-session targets')
        # Only create labels for dates that have a full five-session horizon WITHIN SAME SPLIT.
        valid_dates=common_dates[:-5]
        fields={k:[] for k in ('market','news','news_mask','returns_1d','returns_5d','reference_close')}
        for offset,date in enumerate(valid_dates):
            next_date=common_dates[offset+1];fifth_date=common_dates[offset+5]
            selected=[grouped[(date,s)] for s in tickers]
            p0=np.array([prices[s].get(date,float('nan')) for s in tickers],dtype='float64')
            p1=np.array([prices[s].get(next_date,float('nan')) for s in tickers],dtype='float64')
            p5=np.array([prices[s].get(fifth_date,float('nan')) for s in tickers],dtype='float64')
            if not np.isfinite(np.r_[p0,p1,p5]).all():
                raise ValueError(f'Missing historical close for {date}/{next_date}/{fifth_date}; check CSV dates')
            fields['market'].append(market[selected]); fields['news'].append(news[selected]);fields['news_mask'].append(mask[selected])
            fields['returns_1d'].append(np.log(p1/p0).astype('float32'))
            fields['returns_5d'].append(np.log(p5/p0).astype('float32'))
            fields['reference_close'].append(p0.astype('float32'))
        # Unknown edges stay zero; do NOT invent competitor/supplier facts.
        relation=np.zeros((len(tickers),len(tickers),3),dtype='float32')
        payload={k:np.stack(v) for k,v in fields.items()}
        payload['relation']=relation
        payload['dates']=np.array(valid_dates,dtype='datetime64[D]')
        payload['tickers']=np.array(tickers)
        if not np.isfinite(payload['market']).all() or not np.isfinite(payload['news']).all():
            raise ValueError(f'Invalid model inputs in split {split}')
        dest=out_dir/f'{split}.npz'
        np.savez_compressed(dest,**payload)
        summary[split]={'samples':len(valid_dates),'first_date':valid_dates[0],'last_date':valid_dates[-1], 'file':str(dest)}
        print(split,summary[split], 'market',payload['market'].shape,'news',payload['news'].shape)
    return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--old-base',required=True)
    ap.add_argument('--history',required=True)
    ap.add_argument('--out',default='data/processed/v3_real')
    ap.add_argument('--tickers',nargs='+',default=['AAPL','MSFT'])
    ap.add_argument('--price-col',default='Close',help='Must match the intended price basis; default raw Close')
    ap.add_argument('--stock-ids',nargs='+',type=int,default=[0,1],help='Experiment 011 integer IDs aligned with --tickers (default: 0 1)')
    a=ap.parse_args()
    convert(a.old_base,a.history,a.out,a.tickers,a.price_col,a.stock_ids)
