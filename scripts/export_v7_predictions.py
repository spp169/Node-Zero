"""Export V7 checkpoint's as-of-date stock forecasts. GPU compute in Slurm only.
Do not use test split until all strategy choices are frozen.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from nodezero_v7.model import NodeZeroV7
from nodezero_v6.news_dataset import V6NewsDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--split', choices=('val','test'), default='val')
    ap.add_argument('--data',default='data/processed/v6_price_only')
    ap.add_argument('--news-index',default='data/processed/v6_multimodal/news_index')
    args = ap.parse_args()
    if args.split == 'test' and not __import__('os').environ.get('NODEZERO_TEST_UNLOCK'):
        raise RuntimeError('TEST RESERVED: freeze strategy first, then explicitly set NODEZERO_TEST_UNLOCK=1')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on allocated GPU via Slurm, not a login node')
    device=torch.device('cuda')
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    cfg=checkpoint['args']
    use_news=not cfg.get('no_news', False)
    ds=V6NewsDataset(args.data,args.split,args.news_index,use_news=use_news)
    loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
    model=NodeZeroV7(market_features=ds.f,news_features=768,hidden=cfg['hidden'],
                     layers=cfg['layers'],heads=cfg['heads'],max_history=max(128,ds.window)).to(device)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.eval()
    relation=ds.relation.float().to(device)
    dates=np.load(Path(args.data)/'dates.npy',mmap_mode='r')
    root=Path(args.output);root.parent.mkdir(parents=True,exist_ok=True)
    written=0
    with root.open('w',newline='') as f,torch.inference_mode():
        writer=csv.writer(f)
        writer.writerow(['asof_date','ticker','predicted_1d_log_return','news_available'])
        for k,batch in enumerate(loader):
            b={key:val.to(device) for key,val in batch.items()}
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                pred=model(b['market'].float(),b['news'].float(),b['news_mask'],relation,asset_mask=b['asset_mask'])
            scores=pred['return_1d'][0].float().cpu().numpy()
            valid=b['asset_mask'][0].cpu().numpy().astype(bool)
            covered=b['news_mask'][0].any(dim=-1).cpu().numpy().astype(bool)
            date=str(dates[int(ds.indices[k])])
            for j,ticker in enumerate(ds.meta['tickers']):
                if valid[j]:
                    if not np.isfinite(scores[j]):raise ValueError(f'Nonfinite forecast for {ticker} {date}')
                    writer.writerow([date,ticker,format(float(scores[j]),'.10g'),int(covered[j])])
                    written+=1
    print(f'EXPORTED V7 split={args.split} news_used={use_news} targets={written} file={root}',flush=True)
    if args.split=='val' and written!=29861:
        raise RuntimeError(f'Unexpected validation records: {written} versus 29861')

if __name__=='__main__':main()
