import csv
import json
from pathlib import Path
from scripts.paper_ledger import run


def test_next_open_cash_and_spy(tmp_path):
    p=tmp_path/'p';p.mkdir()
    dates=['2023-01-02','2023-01-03','2023-01-04','2023-01-05']
    for ticker,opens,closes in [
      ('AAPL',[100,110,120,130],[105,115,125,135]),
      ('MSFT',[200,200,200,200],[200,200,200,200]),
      ('SPY',[300,300,300,300],[300,303,306,309])]:
        with (p/f'{ticker}.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['Date','Open','Close'])
            for d,o,c in zip(dates,opens,closes):w.writerow([d,o,c])
    signal=tmp_path/'signals.csv'
    signal.write_text('asof_date,ticker,pred_return_1d\n2023-01-02,AAPL,0.03\n2023-01-02,MSFT,-0.01\n2023-01-03,AAPL,-0.03\n2023-01-03,MSFT,-0.02\n')
    result=run(signal,p,p/'SPY.csv',tmp_path/'out',initial_cash=1000,top_k=1,max_weight=.5,cost_bps=0)
    rows=list(csv.DictReader((tmp_path/'out'/'daily_portfolio.csv').open()))
    trades=list(csv.DictReader((tmp_path/'out'/'trades.csv').open()))
    assert len(rows)==2
    assert rows[0]['execution_date']=='2023-01-03'
    assert float(rows[0]['AAPL_shares']) == 500/110
    assert round(float(rows[0]['portfolio_eod']),5)==round(500+(500/110)*115,5)
    assert float(trades[0]['execution_price'])==110
    assert any(t['action']=='SELL' and t['execution_date']=='2023-01-04' for t in trades)
    assert float(rows[1]['cash_eod']) > 1000
    assert result['paper_only'] is True
    assert result['ending_spy_value']==1000*(306/300)


def test_costs_and_cash_limits(tmp_path):
    p=tmp_path/'p';p.mkdir()
    for s in ['AAPL','MSFT','SPY']:
        (p/f'{s}.csv').write_text('Date,Open,Close\n2023-01-02,100,100\n2023-01-03,100,100\n')
    f=tmp_path/'pred.csv';f.write_text('asof_date,ticker,pred_return_1d\n2023-01-02,AAPL,0.02\n2023-01-02,MSFT,0.01\n')
    result=run(f,p,p/'SPY.csv',tmp_path/'o',initial_cash=1000,top_k=2,max_weight=.5,cost_bps=10)
    row=next(csv.DictReader((tmp_path/'o'/'daily_portfolio.csv').open()))
    assert float(row['cash_eod'])>=0
    assert result['ending_portfolio_value']<1000
