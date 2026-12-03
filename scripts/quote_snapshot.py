"""Mac-side quote snapshot using yfinance; NOT guaranteed real time.
For research UI only. Never label it exchange-real-time without vendor confirmation.
"""
import argparse,csv
from pathlib import Path
from datetime import datetime,timezone

def fetch(tickers,out):
    import yfinance as yf
    rows=[]
    for ticker in tickers:
        df=yf.Ticker(ticker).history(period='5d',interval='1d',auto_adjust=False)
        if df.empty:raise ValueError(f'No quotes returned for {ticker}')
        row=df.iloc[-1];stamp=df.index[-1].isoformat()
        rows.append({'ticker':ticker,'provider_bar_timestamp':stamp,
            'retrieved_at_utc':datetime.now(timezone.utc).isoformat(),
            'price':float(row['Close']),'feed':'yfinance daily historical bar (may be delayed)'})
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print(f'Wrote {len(rows)} quotes to {out}. This feed is NOT verified real time.')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--tickers',nargs='+',default=['AAPL','MSFT'])
    a.add_argument('--out',default='runs/live/quote_snapshot.csv');x=a.parse_args();fetch(x.tickers,x.out)
