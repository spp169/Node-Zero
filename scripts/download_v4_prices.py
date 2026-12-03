"""Download reproducible OHLCV histories on a network-connected laptop.

Research data only. Ticker selection introduces survivorship bias.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_TICKERS = (
    'AAPL MSFT NVDA GOOGL AMZN TSLA WMT COST JPM BAC GS V '
    'JNJ UNH ABBV PFE XOM CVX CAT GE'
).split()


def fetch(tickers, output, start, end, min_rows=300, sleep_seconds=0.6):
    import pandas as pd
    import yfinance as yf
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    report = {'retrieved_utc':datetime.now(timezone.utc).isoformat(),
              'start':start,'end_exclusive':end,'source':'yfinance Ticker.history',
              'ticker_universe':tickers,'results':{}}
    errors = []
    for symbol in tickers:
        try:
            hist = yf.Ticker(symbol).history(start=start,end=end,auto_adjust=False,actions=True)
            if hist.empty or len(hist)<min_rows:
                raise ValueError(f'only {len(hist)} bars')
            if isinstance(hist.columns,pd.MultiIndex):
                raise ValueError('unexpected multi-index columns')
            hist = hist.reset_index()
            hist.columns = [str(c).strip() for c in hist.columns]
            first = hist.columns[0]
            if first != 'Date': hist = hist.rename(columns={first:'Date'})
            hist['Date'] = pd.to_datetime(hist['Date'],utc=True).dt.strftime('%Y-%m-%d')
            for c in ['Open','High','Low','Close','Volume']:
                if c not in hist: raise ValueError(f'missing {c}')
            for c in ['Adj Close','Dividends','Stock Splits']:
                if c not in hist:
                    if c=='Adj Close': hist[c]=hist['Close']
                    else: hist[c]=0.0
            hist=hist[['Date','Open','High','Low','Close','Adj Close','Volume','Dividends','Stock Splits']].copy()
            hist=hist.dropna(subset=['Open','High','Low','Close','Volume'])
            hist=hist.sort_values('Date').drop_duplicates('Date')
            if len(hist)<min_rows: raise ValueError('insufficient valid daily bars')
            if not (hist[['Open','High','Low','Close']]>0).all().all():
                raise ValueError('nonpositive OHLC')
            hist.to_csv(output/f'{symbol}.csv',index=False)
            report['results'][symbol]={'rows':len(hist),'first_date':hist['Date'].iloc[0],
                                       'last_date':hist['Date'].iloc[-1], 'status':'ok'}
            print(f'{symbol:6s} {len(hist):5d} {hist["Date"].iloc[0]} .. {hist["Date"].iloc[-1]}',flush=True)
        except Exception as exc:
            errors.append(symbol)
            report['results'][symbol]={'status':'failed','error':str(exc)}
            print(f'{symbol:6s} ERROR: {exc}',flush=True)
        time.sleep(sleep_seconds)
    (output/'download_manifest.json').write_text(json.dumps(report,indent=2))
    if errors: raise SystemExit(f'Failed tickers: {errors}. Retry before building; see manifest.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='runs/v4_prices')
    p.add_argument('--start',default='2018-01-01')
    p.add_argument('--end',default='2026-11-26',help='Exclusive end date')
    p.add_argument('--tickers',nargs='+',default=DEFAULT_TICKERS)
    p.add_argument('--min-rows',type=int,default=300)
    a=p.parse_args()
    if len(set(a.tickers))!=len(a.tickers):p.error('duplicate tickers')
    fetch(a.tickers,a.out,a.start,a.end,a.min_rows)

if __name__=='__main__':main()
