import numpy as np
import pandas as pd
import pytest
from scripts.build_v4_prices import build


def write_stock(path, days, seed, split=False):
    rng=np.random.default_rng(seed)
    prices=100*np.exp(np.cumsum(rng.normal(0,0.004,len(days))))
    frame=pd.DataFrame({'Date':days.strftime('%Y-%m-%d'),'Open':prices*0.999,
        'High':prices*1.007,'Low':prices*0.992,'Close':prices,
        'Volume':np.full(len(days),1000000), 'Stock Splits':np.zeros(len(days))})
    if split:frame.loc[len(frame)//2,'Stock Splits']=2
    frame.iloc[::-1].to_csv(path,index=False)


def test_build_split_and_targets(tmp_path):
    raw=tmp_path/'raw';raw.mkdir();out=tmp_path/'out'
    dates=pd.bdate_range('2022-01-03','2025-12-31')
    write_stock(raw/'AAA.csv',dates,10)
    write_stock(raw/'BBB.csv',dates,11)
    info=build(raw,out,['AAA','BBB'],window=30,
               train_end='2024-01-01',val_end='2025-01-01',test_end='2026-01-01')
    assert info['splits']['train']['samples']>100
    assert info['splits']['val']['samples']>100
    with np.load(out/'train.npz') as z:
        assert z['market'].shape[1:]==(2,30,16)
        assert z['news'].shape[1:]==(2,1,768)
        assert not z['news_mask'].any()
        assert np.array_equal(z['relation'],np.zeros((2,2,3)))
        assert np.isfinite(z['market']).all()
        assert np.all(z['dates'][1:]>z['dates'][:-1])
        date=str(z['dates'][0]); p=z['reference_close'][0,0]
        source=pd.read_csv(raw/'AAA.csv').sort_values('Date').reset_index(drop=True)
        i=source.index[source['Date']==date][0]
        assert np.isclose(p,source['Close'][i])
        assert np.isclose(z['returns_5d'][0,0],np.log(source['Close'][i+5]/p))
        assert np.isclose(z['returns_1d'][0,0],np.log(source['Close'][i+1]/p),atol=1e-6)
    with np.load(out/'normalization.npz') as z:assert z['mean'].shape==(16,)


def test_missing_split_calendar_fails(tmp_path):
    path=tmp_path/'AAA.csv'
    path.write_text('Date,Open,High,Low,Close,Volume\n2023-01-01,1,1,1,1,1\n')
    from scripts.build_v4_prices import read_stock
    with pytest.raises(ValueError,match='Stock Splits'):read_stock(path)


def test_excludes_split_windows(tmp_path):
    raw=tmp_path/'raw';raw.mkdir();out=tmp_path/'out'
    days=pd.bdate_range('2022-01-03','2025-12-31')
    write_stock(raw/'AAA.csv',days,10,split=True)
    write_stock(raw/'BBB.csv',days,11)
    build(raw,out,['AAA','BBB'])
    with np.load(out/'train.npz') as z:
        # No training input or target should include the split event.
        split_date=days[len(days)//2]
        assert not np.any((z['dates']>=np.datetime64(split_date-pd.offsets.BDay(5))) &
                          (z['dates']<=np.datetime64(split_date+pd.offsets.BDay(30))))


def test_adjusted_mode_preserves_continuous_split_window(tmp_path):
    raw=tmp_path/'raw';raw.mkdir()
    days=pd.bdate_range('2022-01-03','2025-12-31')
    write_stock(raw/'AAA.csv',days,10,split=True)
    write_stock(raw/'BBB.csv',days,11)
    info=build(raw,tmp_path/'out',['AAA','BBB'],split_policy='validate-adjusted')
    assert info['split_policy']=='validate-adjusted'
    with np.load(tmp_path/'out'/'val.npz') as data:
        split_date=days[len(days)//2].to_datetime64().astype('datetime64[D]')
        assert np.any(data['dates']==split_date)


def test_adjusted_mode_rejects_unadjusted_split_jump(tmp_path):
    raw=tmp_path/'raw';raw.mkdir()
    days=pd.bdate_range('2022-01-03','2025-12-31')
    write_stock(raw/'AAA.csv',days,10,split=True)
    write_stock(raw/'BBB.csv',days,11)
    data=pd.read_csv(raw/'AAA.csv')
    split_date=days[len(days)//2].strftime('%Y-%m-%d')
    # A real unadjusted 2-for-1 split causes the post-event price roughly to halve.
    data.loc[data['Date']>=split_date, ['Open','High','Low','Close']]*=0.5
    data.to_csv(raw/'AAA.csv',index=False)
    with pytest.raises(ValueError, match='Possible unadjusted split prices'):
        build(raw,tmp_path/'out',['AAA','BBB'],split_policy='validate-adjusted')
