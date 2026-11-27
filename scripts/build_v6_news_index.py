"""Point-in-time FinBERT index for V6. Run on Perlmutter login node; no GPU.

Forecast made after 16:00 America/New_York on each market date. Headlines with
UTC timestamp <= cutoff and >= cutoff - lookback_days are eligible. Index stores
up to top_k newest headlines per eligible ticker-date, references immutable
article rows in a float16 embedding memmap; no fake articles are generated.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--price-data',default='data/processed/v6_price_only')
    p.add_argument('--news-csv',default='data/processed/v6_multimodal/merged_news_125stocks.csv')
    p.add_argument('--cache',default='data/processed/v6_multimodal/finbert_cache')
    p.add_argument('--out',default='data/processed/v6_multimodal/news_index')
    p.add_argument('--top-k',type=int,default=8)
    p.add_argument('--lookback-days',type=int,default=7)
    a=p.parse_args()
    if a.top_k<1 or a.lookback_days<1: p.error('top-k and lookback-days must be positive')
    root=Path(a.price_data); out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    price_meta=json.loads((root/'manifest.json').read_text())
    tickers=price_meta['tickers']; ticker_pos={s:i for i,s in enumerate(tickers)}
    dates=np.load(root/'dates.npy',allow_pickle=False)
    eligible=np.load(root/'eligible.npy',mmap_mode='r')
    D,S=eligible.shape
    assert len(dates)==D and len(tickers)==S
    manifest=json.loads((Path(a.cache)/'manifest.json').read_text())
    expected=int(manifest['article_count'])
    embed_file=out/'embeddings_f16.npy'
    embeddings=np.lib.format.open_memmap(embed_file,mode='w+',dtype=np.float16,shape=(expected,768))
    key_to_row={}
    offset=0
    files=sorted(Path(a.cache).glob('chunk_*.npz'))
    for path in files:
        with np.load(path,allow_pickle=False) as z:
            keys=z['keys']; vec=z['embeddings']
            if vec.shape!=(len(keys),768) or not np.isfinite(vec).all():raise ValueError(f'Bad chunk {path}')
            n=len(keys)
            embeddings[offset:offset+n]=vec.astype(np.float16)
            for j,key in enumerate(keys):
                if str(key) in key_to_row:raise ValueError(f'Duplicate encoded key {key}')
                key_to_row[str(key)]=offset+j
            offset+=n
    if offset!=expected:raise ValueError(f'Cache count mismatch: {offset}!={expected}')
    embeddings.flush();del embeddings
    print('Embedding table written:',offset,'x 768 float16',flush=True)
    csv.field_size_limit(32*1024*1024)
    news={s:[] for s in tickers}
    matched=0
    with Path(a.news_csv).open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            t=row['Stock_symbol'].strip().upper()
            if t not in ticker_pos:raise ValueError(f'Unknown ticker {t}')
            url=row['Url'].strip();date=row['Date'].strip(); title=row['Article_title'].strip()
            key=json.dumps([t,url or f'{date}|{title}'],ensure_ascii=False)
            if key not in key_to_row:raise ValueError(f'Article key absent in cache: {key[:200]}')
            dt=datetime.fromisoformat(date)
            if dt.tzinfo is None:raise ValueError(f'Naive timestamp {date}')
            ts=int(dt.astimezone(timezone.utc).timestamp())
            news[t].append((ts,key_to_row[key]));matched+=1
    if matched!=expected:raise ValueError(f'CSV count mismatch {matched}!={expected}')
    del key_to_row
    for t in tickers: news[t].sort()
    lookup={t:(np.asarray([v[0] for v in rows],dtype=np.int64),
               np.asarray([v[1] for v in rows],dtype=np.int32))
            for t,rows in news.items()}
    ny=ZoneInfo('America/New_York')
    cutoff=np.zeros(D,dtype=np.int64)
    for i,day in enumerate(dates.astype('datetime64[D]').astype(str)):
        d=datetime.fromisoformat(day)
        cutoff[i]=int(datetime.combine(d.date(),time(16,0),tzinfo=ny).timestamp())
    idx=np.lib.format.open_memmap(out/'article_indices.npy',mode='w+',dtype=np.int32,shape=(D,S,a.top_k))
    idx[:]=-1
    counts=Counter();available=0
    for i in range(D):
        lo=cutoff[i]-a.lookback_days*86400
        for j,t in enumerate(tickers):
            if not eligible[i,j]:continue
            ts,rows=lookup[t]
            right=int(np.searchsorted(ts,cutoff[i],side='right'))
            left=int(np.searchsorted(ts,lo,side='left'))
            if right<=left:continue
            selected=rows[max(left,right-a.top_k):right][::-1]
            idx[i,j,:len(selected)]=selected
            available+=1
            counts[dates[i].astype('datetime64[Y]').astype(str)]+=1
    idx.flush();del idx
    np.save(out/'cutoff_utc_seconds.npy',cutoff)
    m={'schema':'v6_news_pit_v1','article_count':expected,'embedding_dim':768,
       'top_k':a.top_k,'lookback_days':a.lookback_days,
       'cutoff':'16:00 America/New_York (assumed regular market close; early closes require audit)',
       'price_dataset':str(root),'model_fingerprint':manifest['model_fingerprint'],
       'news_csv':str(a.news_csv),'covered_eligible_stock_dates':available,
       'covered_eligible_by_year':dict(sorted(counts.items())),
       'missing_news_is_masked':True,'relations_used':False,
       'no_test_targets_used_for_training':True,
       'caveats':['No early-close calendar verification','Publication time is source-reported, not independently audited',
                  'float16 embeddings introduce small quantization error']}
    (out/'manifest.json').write_text(json.dumps(m,indent=2))
    print(json.dumps(m,indent=2),flush=True)
    print('V6 NEWS INDEX BUILD COMPLETE',flush=True)

if __name__=='__main__':main()
