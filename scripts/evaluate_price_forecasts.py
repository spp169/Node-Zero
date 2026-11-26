"""Run out-of-sample numerical forecasts from one trusted locally trained checkpoint."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from nodezero_v2.dataset import NPZForecastDataset
from nodezero_v2.model import NodeZeroV2

def evaluate(checkpoint,data,out,batch_size=16):
    ds=NPZForecastDataset(data)
    # Load only checkpoints produced by trusted local training; weights_only blocks pickle gadgets.
    ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
    a=ckpt['args']
    model=NodeZeroV2(market_features=ds.data['market'].shape[-1],news_features=ds.data['news'].shape[-1],
       hidden=a['hidden'],heads=a['heads'],layers=a['layers'],max_history=max(128,ds.data['market'].shape[2]))
    model.load_state_dict(ckpt['model']);model.eval()
    relation=ds.relation.float()
    pred1=[];pred5=[]
    with torch.no_grad():
        for b in DataLoader(ds,batch_size=batch_size,shuffle=False):
            r=model(b['market'].float(),b['news'].float(),b['news_mask'],relation)
            pred1.append(r['return_1d'].cpu().numpy());pred5.append(r['return_5d'].cpu().numpy())
    p1=np.concatenate(pred1);p5=np.concatenate(pred5)
    price_asset_count = ds.data['reference_close'].shape[1]
    with np.load(data, allow_pickle=False) as z:
        if 'dates' not in z.files:
            raise ValueError('Dataset has no dates metadata')

        dates = z['dates'].astype('datetime64[D]').astype(str)

        if 'tickers' in z.files:
            tickers = z['tickers'].astype(str)
        else:
            ticker_map_path = Path(data).parent / 'ticker_map.json'

            if not ticker_map_path.exists():
                raise ValueError(
                    f'Missing ticker metadata: {ticker_map_path}'
                )

            ticker_map = json.loads(
                ticker_map_path.read_text()
            )

            expected_keys = {
                str(i) for i in range(price_asset_count)
            }

            if set(ticker_map) != expected_keys:
                raise ValueError(
                    'Ticker map does not match asset dimension'
                )

            tickers = np.array([
                ticker_map[str(i)]
                for i in range(price_asset_count)
            ])
    price=ds.data['reference_close'];t1=ds.data['returns_1d'];t5=ds.data['returns_5d']
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,date in enumerate(dates):
        for j,s in enumerate(tickers):
            rows.append({'asof_date':date,'ticker':s,'reference_close':float(price[i,j]),
                'pred_return_1d':float(p1[i,j]),'pred_return_5d':float(p5[i,j]),
                'pred_price_1d':float(price[i,j]*np.exp(p1[i,j])),
                'pred_price_5d':float(price[i,j]*np.exp(p5[i,j])),
                'actual_price_1d':float(price[i,j]*np.exp(t1[i,j])),
                'actual_price_5d':float(price[i,j]*np.exp(t5[i,j]))})
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    def mae(h):return float(np.mean(np.abs(price*np.exp(h[0])-price*np.exp(h[1]))))
    summary={'samples':len(rows),'mae_1d':mae((p1,t1)),'naive_1d_mae':mae((np.zeros_like(t1),t1)),
             'mae_5d':mae((p5,t5)),'naive_5d_mae':mae((np.zeros_like(t5),t5)),
             'validation_only_until_reserved_test_policy_decided':True}
    (out.parent/(out.stem+'_metrics.json')).write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2));return summary

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',required=True);ap.add_argument('--data',required=True)
    ap.add_argument('--out',default='runs/real_forecasts/val_predictions.csv');a=ap.parse_args()
    evaluate(a.checkpoint,a.data,a.out)
