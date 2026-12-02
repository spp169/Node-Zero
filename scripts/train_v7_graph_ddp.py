"""V7 GPU DDP: gated financial news and per-date stock-ranking objective."""
import argparse
import json
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from nodezero_v7.graph_dataset import V7GraphNewsDataset
from nodezero_v7.graph_model import NodeZeroV7Graph, make_optimizer_v7, portfolio_loss


def run():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='data/processed/v6_price_only')
    p.add_argument('--news-index',default='data/processed/v6_multimodal/news_index')
    p.add_argument('--no-graph',action='store_true',help='Disable financial graph relationships')
    p.add_argument('--no-news',action='store_true',help='Price-only control: identical news tensor shape but all masks false')
    p.add_argument('--out',required=True)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=1,help='Per GPU; begin at one for memory feasibility')
    p.add_argument('--hidden',type=int,default=256)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--heads',type=int,default=8)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--max-steps',type=int,default=0)
    p.add_argument('--rank-weight',type=float,default=.003)
    p.add_argument('--relative-weight',type=float,default=.5)
    p.add_argument('--price-lr',type=float,default=3e-4)
    p.add_argument('--news-lr',type=float,default=1e-4)
    p.add_argument('--checkpoint-metric',choices=['ic','rmse'],default='ic')

    p.add_argument('--relationships-csv',required=True)
    a=p.parse_args()
    distributed=int(os.environ.get('WORLD_SIZE','1'))>1
    if distributed:dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
    rank=int(os.environ.get('RANK','0'))
    world=int(os.environ.get('WORLD_SIZE','1'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if torch.cuda.is_available():
        seen=torch.cuda.device_count()
        device_idx=0 if seen==1 else local
        if device_idx>=seen:raise RuntimeError(f'LOCAL_RANK={local}, visible CUDA count={seen}')
        torch.cuda.set_device(device_idx);device=torch.device('cuda',device_idx)
    else:device=torch.device('cpu')
    torch.manual_seed(a.seed)
    train=V7GraphNewsDataset(a.data,'train',a.news_index,relationships_csv=a.relationships_csv,use_news=not a.no_news)
    val=V7GraphNewsDataset(a.data,'val',a.news_index,relationships_csv=a.relationships_csv,use_news=not a.no_news)
    if train.s!=val.s:raise ValueError('Asset universe mismatch')
    if len(train)<world*a.batch_size:raise ValueError('Too few samples for distributed batch')
    sampler=DistributedSampler(train,shuffle=True,drop_last=True) if distributed else None
    trloader=DataLoader(train,batch_size=a.batch_size,shuffle=sampler is None,sampler=sampler,
                        drop_last=True,num_workers=0,pin_memory=device.type=='cuda')
    vloader=DataLoader(val,batch_size=a.batch_size,shuffle=False,num_workers=0)
    network=NodeZeroV7Graph(market_features=train.f,news_features=768,hidden=a.hidden,
                       heads=a.heads,layers=a.layers,max_history=max(128,train.window)).to(device)
    optimizer=make_optimizer_v7(network,price_lr=a.price_lr,news_lr=a.news_lr)
    if distributed:network=DDP(network,device_ids=[device.index] if device.type=='cuda' else None)
    outdir=Path(a.out)
    if rank==0:outdir.mkdir(parents=True,exist_ok=True)
    if distributed:dist.barrier()
    best=-float('inf') if a.checkpoint_metric=='ic' else float('inf')
    def forward(model,b):
        batch,s=b['market'].shape[:2]
        return model(b['market'].float(),b['news'].float(),b['news_mask'],(torch.zeros_like(b['relation']) if a.no_graph else b['relation']).float(),asset_mask=b['asset_mask'])

    def mark_training_phase(epoch, event):
        folder = os.environ.get("NZ_MONITOR_DIR")
        if not folder:
            return
        path = Path(folder) / f"phase_rank{rank}.csv"
        with path.open("a") as f:
            f.write(f"{time.time():.6f},{rank},{epoch},{event}\n")

    for epoch in range(a.epochs):
        if sampler is not None:sampler.set_epoch(epoch)
        network.train()
        if device.type=='cuda':
            torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
        mark_training_phase(epoch, 'start')
        t=time.monotonic(); processed=0;stocks=0;running=0.0
        steps_taken=0
        for batch in trloader:
            b={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                pred=forward(network,b)
                loss,_=portfolio_loss(pred,b['returns_1d'].float(),b['returns_5d'].float(),b['asset_mask'],
                                      relative_weight=a.relative_weight,rank_weight=a.rank_weight)
            loss.backward();torch.nn.utils.clip_grad_norm_(network.parameters(),1.0)
            optimizer.step()
            processed+=b['market'].shape[0];stocks+=int(b['asset_mask'].sum().item());running+=float(loss.item())
            steps_taken+=1
            if a.max_steps and steps_taken>=a.max_steps:break
        if device.type=='cuda':torch.cuda.synchronize(device)
        mark_training_phase(epoch, 'end')
        seconds=time.monotonic()-t
        stat=torch.tensor([processed,stocks,seconds,
                           torch.cuda.max_memory_allocated(device)/1024**3 if device.type=='cuda' else 0.0,
                           running,steps_taken],device=device,dtype=torch.float64)
        if distributed:
            dist.all_reduce(stat[:2],op=dist.ReduceOp.SUM)
            dist.all_reduce(stat[2:4],op=dist.ReduceOp.MAX)
            dist.all_reduce(stat[4:],op=dist.ReduceOp.SUM)
            dist.barrier()
        if rank==0:
            model_eval=network.module if distributed else network
            model_eval.eval()
            sqerr=0.0;num=0;abs_price=0.0;daily_ic=[];daily_pearson=[];daily_spread=[]
            with torch.no_grad():
                for batch in vloader:
                    b={k:v.to(device) for k,v in batch.items()}
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device.type=='cuda'):
                        pred=forward(model_eval,b)
                    mask=b['asset_mask'].bool()
                    err=pred['return_1d'][mask].float()-b['returns_1d'][mask].float()
                    sqerr+=float(err.square().sum().item());num+=int(mask.sum().item())
                    close=b['reference_close'][mask].float()
                    predicted=close*pred['return_1d'][mask].float().exp()
                    actual=close*b['returns_1d'][mask].float().exp()
                    abs_price+=float((predicted-actual).abs().sum().item())
                    # Each row represents one trading date; compute day-level cross-section IC.
                    values=pred['return_1d'].float()
                    target=b['returns_1d'].float()
                    for row in range(mask.shape[0]):
                        mm=mask[row] & torch.isfinite(values[row]) & torch.isfinite(target[row])
                        if int(mm.sum()) < 20: continue
                        x=values[row,mm].cpu()
                        y=target[row,mm].cpu()
                        if x.std().item() < 1e-10 or y.std().item() < 1e-10: continue
                        def pearson(a,b):
                            a=a-a.mean();b=b-b.mean()
                            return float((a*b).sum()/((a.square().sum()*b.square().sum()).sqrt()+1e-12))
                        def ranks(v):
                            order=torch.argsort(v,stable=True)
                            result=torch.empty_like(order)
                            result[order]=torch.arange(len(v),device=v.device)
                            return result.float()
                        daily_ic.append(pearson(ranks(x),ranks(y)))
                        daily_pearson.append(pearson(x,y))
                        sortidx=torch.argsort(x,descending=True)
                        k=min(10,len(sortidx)//2)
                        daily_spread.append(float(y[sortidx[:k]].mean()-y[sortidx[-k:]].mean()))
            rmse=(sqerr/num)**.5 if num else float('nan')
            mean_ic=sum(daily_ic)/len(daily_ic) if daily_ic else float('nan')
            mean_pearson=sum(daily_pearson)/len(daily_pearson) if daily_pearson else float('nan')
            mean_spread=sum(daily_spread)/len(daily_spread) if daily_spread else float('nan')
            log={'epoch':epoch,'world_size':world,'train_epoch_seconds':float(stat[2]),
                 'train_date_examples':int(stat[0]),'train_valid_stock_targets':int(stat[1]),
                 'date_examples_per_second':float(stat[0]/stat[2]),
                 'valid_stock_targets_per_second':float(stat[1]/stat[2]),
                 'peak_gpu_memory_gb':float(stat[3]),'train_loss':float(stat[4]/stat[5]),
                 'val_valid_stock_targets':num,'val_log_return_rmse':rmse,
                 'val_price_mae':abs_price/num if num else float('nan'),
                 'val_daily_spearman_ic':mean_ic,'val_daily_pearson_ic':mean_pearson,
                 'val_top10_bottom10_log_spread':mean_spread,'val_ic_dates':len(daily_ic),
                 'rank_weight':a.rank_weight,'relative_weight':a.relative_weight,
                 'price_lr':a.price_lr,'news_lr':a.news_lr,
                 'news_used':not a.no_news,'relations_used':not a.no_graph,'relationships_csv':a.relationships_csv,'max_steps':a.max_steps}
            print(json.dumps(log),flush=True)
            with (outdir/'metrics.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
            chosen=mean_ic if a.checkpoint_metric=='ic' else rmse
            improved=(chosen>best) if a.checkpoint_metric=='ic' else (chosen<best)
            if improved:
                best=chosen
                torch.save({'model':model_eval.state_dict(),'args':vars(a),'epoch':epoch,'metadata':'V7 GRAPH FINBERT' if not a.no_news else 'V7 GRAPH NO NEWS CONTROL'},outdir/'best.pt')
        if distributed:dist.barrier()
    if distributed:dist.destroy_process_group()

if __name__=='__main__':run()
