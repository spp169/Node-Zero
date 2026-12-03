import csv
from pathlib import Path
import numpy as np
import pytest
from scripts.prepare_exp011_prices import load_prices,convert


def make_price(path, dates, base):
    with open(path,'w',newline='') as f:
        w=csv.writer(f);w.writerow(['Date','Open','Close'])
        for i,d in enumerate(dates):w.writerow([d,base+i,base+i+0.5])

def test_real_converter_grouped_and_split_safe(tmp_path):
    old=tmp_path/'old';old.mkdir();history=tmp_path/'hist';history.mkdir();out=tmp_path/'new'
    all_dates=[]
    for split,start in [('train',1),('val',13),('test',25)]:
        days=(np.datetime64('2023-01-01')+np.arange(start-1,start+11).astype('timedelta64[D]')).astype(str).tolist()
        all_dates.extend(days)
        dates=np.repeat(np.array(days,dtype='datetime64[D]'),2)
        stocks=np.tile(np.array(['AAPL','MSFT']),len(days))
        n=len(dates)
        np.savez_compressed(old/f'multimodal_{split}_normalized.npz',
            market=np.ones((n,3,2),dtype='float32'),
            news=np.ones((n,2,8),dtype='float32'),
            news_mask=np.ones((n,2),dtype='bool'),dates=dates,stocks=stocks)
    for s,b in [('AAPL',100),('MSFT',200)]:make_price(history/f'{s}.csv',all_dates,b)
    result=convert(old,history,out)
    assert result['train']['samples']==7
    with np.load(out/'train.npz') as z:
        assert z['market'].shape==(7,2,3,2)
        assert z['news'].shape==(7,2,2,8)
        assert z['reference_close'].shape==(7,2)
        assert z['returns_5d'].shape==(7,2)
        assert z['relation'].sum()==0
        assert z['dates'][-1]==np.datetime64('2023-01-07')
    with np.load(out/'val.npz') as z:assert z['dates'][0]==np.datetime64('2023-01-13')


def test_real_converter_integer_stock_ids(tmp_path):
    old=tmp_path/'old';old.mkdir();history=tmp_path/'hist';history.mkdir();out=tmp_path/'new'
    all_dates=[]
    for split,start in [('train',1),('val',13),('test',25)]:
        days=(np.datetime64('2023-01-01')+np.arange(start-1,start+11).astype('timedelta64[D]')).astype(str).tolist()
        all_dates.extend(days)
        n=len(days)*2
        np.savez_compressed(old/f'multimodal_{split}_normalized.npz',
            market=np.ones((n,3,2),dtype='float32'),
            news=np.ones((n,2,8),dtype='float32'),
            news_mask=np.ones((n,2),dtype='bool'),
            dates=np.repeat(np.array(days,dtype='datetime64[D]'),2),
            stocks=np.tile(np.array([0,1],dtype='int64'),len(days)))
    for ticker,base in [('AAPL',100),('MSFT',200)]:
        make_price(history/f'{ticker}.csv',all_dates,base)
    result=convert(old,history,out,stock_ids=(0,1))
    assert result['train']['samples']==7
    with np.load(out/'train.npz') as z:
        assert z['tickers'].tolist()==['AAPL','MSFT']
        assert z['market'].shape==(7,2,3,2)
        assert z['returns_1d'].shape==(7,2)


def test_invalid_price_headers(tmp_path):
    p=tmp_path/'bad.csv';p.write_text('Date,Adj Close\n2023-01-01,100\n')
    with pytest.raises(ValueError,match='expected Date and Close'):load_prices(p)

def test_ipo_no_bogus_buy(tmp_path):
    from scripts.ipo_scenario import screen
    p=tmp_path/'ipo.csv'
    p.write_text('ipo_date,company,sector,offer_price,first_trade_open,return_20d\n'
                 '2020-01-01,Sample,Software,10,12,0.15\n')
    assert screen(p,'Software')['assessment']=='INSUFFICIENT_EVIDENCE'

def test_paper_intent_rejects_stale_forecast(tmp_path):
    from scripts.paper_decisions import generate
    f=tmp_path/'forecast.csv';f.write_text('asof_date,ticker,pred_return_1d\n2023-01-01,AAPL,0.02\n')
    q=tmp_path/'quote.csv';q.write_text('ticker,provider_bar_timestamp,price\nAAPL,2026-11-19T16:00:00-05:00,250\n')
    with pytest.raises(ValueError,match='stale/forward'):
        generate(f,q,tmp_path/'out.json',asof='2026-11-19')


def test_paper_intent_never_trades(tmp_path):
    from scripts.paper_decisions import generate
    import json
    f=tmp_path/'forecast.csv';f.write_text('asof_date,ticker,pred_return_1d\n2026-11-19,AAPL,0.02\n2026-11-19,MSFT,-0.02\n')
    q=tmp_path/'quote.csv';q.write_text('ticker,provider_bar_timestamp,price\nAAPL,2026-11-19T16:00:00-05:00,250\nMSFT,2026-11-19T16:00:00-05:00,400\n')
    out=tmp_path/'proposals.json'
    intents=generate(f,q,out,asof='2026-11-19')
    assert sum(i['target_weight'] for i in intents)<=1
    assert all(i['execution_status']=='NOT_SUBMITTED' for i in intents)
    assert all('PAPER_' in i['action'] for i in intents)
    assert json.loads(out.read_text())['paper_order_intents']==intents

def test_paper_portfolio_uses_next_open_not_same_close(tmp_path):
    from scripts.paper_portfolio import build
    prices=tmp_path/'prices';prices.mkdir()
    days=['2023-01-02','2023-01-03','2023-01-04','2023-01-05','2023-01-06']
    # Buy signaled on Jan 2 executes at Jan 3 open (not Jan 2 close).
    for name,vals in [('AAPL',[100,110,121,133.1,146.41]),
                      ('MSFT',[200,200,200,200,200]),('SPY',[300,300,300,300,300])]:
        with open(prices/f'{name}.csv','w',newline='') as f:
            w=csv.writer(f);w.writerow(['Date','Open','Close'])
            for d,v in zip(days,vals):w.writerow([d,v,v*2])
    sig=tmp_path/'pred.csv'
    sig.write_text('asof_date,ticker,pred_return_1d\n'
       '2023-01-02,AAPL,0.1\n2023-01-02,MSFT,-0.1\n'
       '2023-01-03,AAPL,0.1\n2023-01-03,MSFT,-0.1\n')
    out=tmp_path/'equity.csv'
    m=build(sig,prices,prices/'SPY.csv',out,cost_bps=0,top_k=1,max_weight=1.)
    assert pytest.approx(m['total_return'],abs=1e-6)==.21
    assert pytest.approx(m['benchmark_total_return'],abs=1e-6)==0.
