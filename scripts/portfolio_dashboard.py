"""Local read-only historical paper-portfolio dashboard. No broker or live trading."""
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Node Zero Paper Portfolio', layout='wide')
st.title('Node Zero | Simulated Portfolio')
st.caption('HISTORICAL PAPER BACKTEST ONLY · Not live predictions · No real orders')
base=Path('runs/paper_ledger')
summary_path=base/'summary.json'
daily_path=base/'daily_portfolio.csv'
trades_path=base/'trades.csv'
if not (summary_path.exists() and daily_path.exists() and trades_path.exists()):
    st.error(f'Missing portfolio files in {base}. Run python -m scripts.paper_ledger first.')
    st.stop()
import json
summary=json.loads(summary_path.read_text())
daily=pd.read_csv(daily_path)
trades=pd.read_csv(trades_path)
col1,col2,col3,col4=st.columns(4)
col1.metric('Initial capital',f"${summary['initial_cash']:,.2f}")
col2.metric('Ending paper portfolio',f"${summary['ending_portfolio_value']:,.2f}",f"{summary['portfolio_return_pct']:+.2f}%")
col3.metric('SPY buy-and-hold',f"${summary['ending_spy_value']:,.2f}",f"{summary['spy_return_pct']:+.2f}%")
col4.metric('Paper transactions',int(summary['trades']))
st.subheader('End-of-day value versus SPY')
chart=daily.set_index('execution_date')[['portfolio_eod','spy_buyhold_eod']]
st.line_chart(chart)
st.subheader('Daily cash, position values and target signals')
st.dataframe(daily.iloc[::-1],use_container_width=True,hide_index=True)
st.subheader('Simulated order ledger')
st.dataframe(trades.iloc[::-1],use_container_width=True,hide_index=True)
st.warning('Backtest starts in 2023, and signals are not current. The current model did not beat simple price persistence on validation MAE. Review historical timestamps and fill assumptions before interpreting any profit.')
