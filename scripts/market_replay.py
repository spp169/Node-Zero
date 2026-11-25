"""Node Zero historical paper-trading replay.

Run: streamlit run scripts/market_replay.py -- --run-dir runs/paper_selective
Requires: streamlit pandas matplotlib
No broker connection and no simulated signals are invented here.
"""
from pathlib import Path
import argparse
import pandas as pd
import streamlit as st

p = argparse.ArgumentParser(add_help=False)
p.add_argument('--run-dir', default='runs/paper_selective')
args, _ = p.parse_known_args()
folder = Path(args.run_dir)
st.set_page_config(page_title='Node Zero | Market Replay', layout='wide')
st.title('NODE ZERO — Historical Market Replay')
st.caption('Paper trades only • Historical 2023 forecasts • Not live signals or investment advice')
daily_path = folder / 'daily_portfolio.csv'
trades_path = folder / 'trades.csv'
if not daily_path.exists() or not trades_path.exists():
    st.error(f'Missing daily_portfolio.csv or trades.csv in {folder}. Copy real simulation outputs first.')
    st.stop()

daily = pd.read_csv(daily_path)
trades = pd.read_csv(trades_path)
mandatory = {'execution_date', 'portfolio_eod', 'spy_buyhold_eod', 'cash_eod'}
if not mandatory.issubset(daily.columns):
    st.error(f'Missing daily portfolio columns: {sorted(mandatory - set(daily.columns))}')
    st.stop()
daily['execution_date'] = pd.to_datetime(daily['execution_date'], errors='raise').dt.normalize()
daily = daily.sort_values('execution_date').reset_index(drop=True)
if daily.empty:
    st.warning('No daily portfolio records.')
    st.stop()
trades['execution_date'] = pd.to_datetime(trades['execution_date'], errors='raise').dt.normalize()
trades = trades.sort_values('execution_date').reset_index(drop=True)
if 'replay_index' not in st.session_state:
    st.session_state.replay_index = 0

st.subheader('Replay controls')
left, right, third = st.columns([1, 1, 4])
with left:
    if st.button('◀ Previous day', width="stretch"):
        st.session_state.replay_index = max(0, st.session_state.replay_index - 1)
with right:
    if st.button('Next day ▶', width="stretch"):
        st.session_state.replay_index = min(len(daily) - 1, st.session_state.replay_index + 1)
with third:
    st.slider('Historical trading day', 0, len(daily) - 1, key='replay_index')

idx = st.session_state.replay_index
row = daily.iloc[idx]
cutoff = row['execution_date']
so_far = daily.iloc[:idx+1].copy()
trades_so_far = trades[trades['execution_date'] <= cutoff].copy()
today_trades = trades[trades['execution_date'] == cutoff].copy()
initial = float(row['initial_cash']) if 'initial_cash' in daily.columns else float(daily.iloc[0]['portfolio_eod'])
portfolio = float(row['portfolio_eod'])
spy = float(row['spy_buyhold_eod'])
cash = float(row['cash_eod'])

st.markdown(f'### {cutoff.date()} — Day {idx + 1} of {len(daily)}')
c1, c2, c3, c4 = st.columns(4)
c1.metric('Paper portfolio', f'${portfolio:,.2f}', f'{(portfolio/initial-1)*100:+.2f}% from start')
c2.metric('SPY buy-and-hold', f'${spy:,.2f}', f'{(spy/initial-1)*100:+.2f}% from start')
c3.metric('Cash balance', f'${cash:,.2f}')
c4.metric('Simulated trades to date', len(trades_so_far))

chart = so_far.set_index('execution_date')[['portfolio_eod','spy_buyhold_eod']]
chart.columns = ['Node Zero paper portfolio', 'SPY benchmark']
st.line_chart(chart)

left, right = st.columns([1, 1])
with left:
    st.subheader('Today’s executed paper trades')
    if today_trades.empty:
        st.info('HOLD — No virtual transactions executed this day.')
    else:
        view = [x for x in ['ticker','action','shares','execution_price','notional','cost','cash_after'] if x in today_trades]
        st.dataframe(today_trades[view], hide_index=True, width="stretch")
with right:
    st.subheader('End-of-day holdings')
    holdings = []
    for col in daily.columns:
        if col.endswith('_shares'):
            ticker = col[:-7]
            holdings.append({'Ticker':ticker,'Shares':float(row[col]),'Market value ($)':float(row.get(f'{ticker}_market_value', 0))})
    if holdings:
        st.dataframe(pd.DataFrame(holdings), hide_index=True, width="stretch")
    else:
        st.info('No per-ticker holdings columns found.')

with st.expander('All transactions executed so far'):
    st.dataframe(trades_so_far, hide_index=True, width="stretch")

st.caption('Playback shows saved historical model-driven actions only. It does not rerun model inference, generate news explanations, fetch live quotes or place orders. Advance with Next day or the timeline; record your screen in VS Code/browser for the presentation.')
