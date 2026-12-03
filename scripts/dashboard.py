"""Local Streamlit dashboard: historical forecasts, paper equity, quote snapshots.
Only paper decision labels. Historical predictions NEVER relabeled as today's forecast.
"""
import argparse
from pathlib import Path

def launch_ui(pred_path,equity_path,quote_path):
    import pandas as pd
    import streamlit as st
    st.set_page_config(page_title='Node Zero research dashboard',layout='wide')
    st.title('Node Zero · Numerical Forecasts & Paper Portfolio')
    st.warning('Research prototype · NO broker trades · forecasts are historical. Quote snapshots may be delayed.')
    pred_path=Path(pred_path);eq_path=Path(equity_path);quote_path=Path(quote_path)
    if pred_path.exists():
        p=pd.read_csv(pred_path); p['asof_date']=pd.to_datetime(p['asof_date'])
        latest=p['asof_date'].max(); st.subheader(f'Historical model forecasts · as of {latest.date()}')
        last=p.loc[p['asof_date']==latest].copy()
        last['paper_signal']=last['pred_return_1d'].apply(lambda r:'PAPER BUY CANDIDATE' if r>0 else 'NO NEW BUY')
        st.dataframe(last[['ticker','reference_close','pred_price_1d','pred_price_5d','actual_price_1d','paper_signal']],use_container_width=True)
        sym=st.selectbox('Historical ticker',sorted(p['ticker'].unique()))
        q=p[p['ticker']==sym].sort_values('asof_date').set_index('asof_date')
        st.line_chart(q[['pred_price_1d','actual_price_1d']])
        st.caption('These predictions use historical data and are not valid current buy/sell instructions.')
    else: st.info(f'Forecast CSV not found: {pred_path}')
    if eq_path.exists():
        e=pd.read_csv(eq_path).set_index('asof_date')
        st.subheader('Historical paper equity, rebased to $10,000')
        st.line_chart(e[['portfolio_equity','spy_equity']]*10000)
        st.caption('Next-open simulated execution; assumes specified trading costs; no actual trades.')
    else:st.info(f'Portfolio CSV not found: {eq_path}; needs SPY Open prices')
    if quote_path.exists():
        q=pd.read_csv(quote_path)
        st.subheader('Latest manually refreshed quote snapshot')
        st.dataframe(q,use_container_width=True)
        st.caption('Historical research forecasts above are NOT refreshed from this quote snapshot.')
    else:st.info('Optional: generate a quote snapshot on Mac using scripts.quote_snapshot')
    st.markdown('**IPO scenario decisions:** not implemented; requires historical IPO comparable data, offer price, dates, and explicit uncertainty.')

if __name__=='__main__':
    launch_ui('runs/real_forecasts/val_predictions.csv', 'runs/real_forecasts/val_equity.csv','runs/live/quote_snapshot.csv')
