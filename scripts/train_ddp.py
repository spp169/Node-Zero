"""Distributed training entry point for REAL, aligned NPZ dataset.
Run with torchrun or one Python process per GPU via Slurm srun.
"""
import argparse, json, os, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader,DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from nodezero_v2.dataset import NPZForecastDataset
from nodezero_v2.model import NodeZeroV2, make_optimizer, multitask_loss
from nodezero_v2.price import prediction_prices


def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train', required=True,help='Prepared chronological train split (.npz)')
    ap.add_argument('--val',required=True,help='Prepared chronological validation split (.npz)')
    ap.add_argument('--out',default='runs/nodezero_v3')
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch-size',type=int,default=8,help='Per-GPU batch size')
    ap.add_argument('--hidden',type=int,default=512)
    ap.add_argument('--layers',type=int,default=6)
    ap.add_argument('--heads',type=int,default=8)
    ap.add_argument('--price-lr',type=float,default=3e-4)
    ap.add_argument('--news-lr',type=float,default=1e-4)
    ap.add_argument('--seed',type=int,default=42)
    a=ap.parse_args()
    distributed = int(os.environ.get('WORLD_SIZE','1'))>1
    if distributed:
        dist.init_process_group('nccl' if torch.cuda.is_available() else 'gloo')
    rank=int(os.environ.get('RANK','0')); world=int(os.environ.get('WORLD_SIZE','1'))
    local=int(os.environ.get('LOCAL_RANK','0'))
    if torch.cuda.is_available():
        visible_gpus = torch.cuda.device_count()
        if visible_gpus == 1:
            device_index = 0
        elif local < visible_gpus:
            device_index = local
        else:
            raise RuntimeError(
                f"LOCAL_RANK={local}, but only {visible_gpus} CUDA devices visible"
            )
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)
        print(
            f"Rank {rank}/{world}: LOCAL_RANK={local}, "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}, "
            f"using cuda:{device_index}",
            flush=True
        )
    else:
        device = torch.device("cpu")
    torch.manual_seed(a.seed)
    train=NPZForecastDataset(a.train);val=NPZForecastDataset(a.val)
    if train.data['relation'].shape!=val.data['relation'].shape:
        raise ValueError('Inconsistent asset universe between splits')
    sampler=DistributedSampler(train,shuffle=True,drop_last=False) if distributed else None
    # Drop incomplete batches in training to keep DDP optimizer steps consistent.
    if distributed and len(train)<world*a.batch_size:
        raise ValueError('Too few training samples for selected global batch size')
    loader=DataLoader(train,batch_size=a.batch_size,sampler=sampler,shuffle=sampler is None,drop_last=True,pin_memory=True)
    vloader=DataLoader(val,batch_size=a.batch_size,shuffle=False)
    model=NodeZeroV2(market_features=train.data['market'].shape[-1],
                     news_features=train.data['news'].shape[-1],hidden=a.hidden,
                     heads=a.heads,layers=a.layers,
                     max_history=max(128,train.data['market'].shape[2])).to(device)
    optim=make_optimizer(model,price_lr=a.price_lr,news_lr=a.news_lr)
    if distributed:model=DistributedDataParallel(model,device_ids=[device.index] if device.type=='cuda' else None)
    relation=train.relation.float().to(device)
    amp=device.type=='cuda'
    best=float('inf'); Path(a.out).mkdir(parents=True,exist_ok=True) if rank==0 else None
    for epoch in range(a.epochs):
        if sampler is not None:sampler.set_epoch(epoch)
        model.train()
        if amp:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        t = time.monotonic()
        total = torch.zeros(2, device=device)
        processed = torch.zeros(1, device=device)

        for batch in loader:
            batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                out=model(batch['market'].float(),batch['news'].float(),batch['news_mask'],relation)
                y1=batch['returns_1d'].float();y5=batch['returns_5d'].float()
                loss=multitask_loss(out,y1,y5,torch.ones_like(y1,dtype=torch.bool))
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
            total+=torch.tensor([loss.detach().float(),1.0],device=device)
            processed += batch['market'].shape[0]
        if amp:
            torch.cuda.synchronize(device)

        elapsed = time.monotonic() - t
        elapsed_tensor = torch.tensor(elapsed, device=device)
        memory_tensor = torch.tensor(
            torch.cuda.max_memory_allocated(device) / 1024**3
            if amp else 0.0,
            device=device,
        )

        if distributed:
            dist.all_reduce(total)
            dist.all_reduce(processed)
            dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
            dist.all_reduce(memory_tensor, op=dist.ReduceOp.MAX)

        elapsed = float(elapsed_tensor.item())
        examples = int(processed.item())
        throughput = examples / elapsed if elapsed > 0 else 0.0
        peak_memory_gb = float(memory_tensor.item())

        if distributed:
            dist.barrier()
        if rank==0:
            # Evaluate on rank zero only, while others wait at the next barrier.
            model_eval=model.module if distributed else model
            model_eval.eval(); err=0.0; count=0; mae_price=0.0
            with torch.no_grad():
                for batch in vloader:
                    batch={k:v.to(device) for k,v in batch.items()}
                    with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=amp):
                        pred=model_eval(batch['market'].float(),batch['news'].float(),batch['news_mask'],relation)
                    target=batch['returns_1d'].float();p=pred['return_1d'].float()
                    err+=(p-target).square().sum().item();count+=target.numel()
                    predicted=prediction_prices(pred,batch['reference_close'].float())['price_1d'].float()
                    actual=batch['reference_close'].float()*target.exp()
                    mae_price+=(predicted-actual).abs().sum().item()
            val_rmse=(err/count)**0.5
            log={'epoch':epoch,'world_size':world,'train_loss':float(total[0]/total[1]),
                 'train_epoch_seconds':elapsed,
                 'train_examples':examples,
                 'train_examples_per_second':throughput,
                 'peak_gpu_memory_gb':peak_memory_gb,
                 'val_log_return_rmse':val_rmse,
                 'val_price_mae':mae_price/count}
            print(json.dumps(log),flush=True)
            with open(Path(a.out)/'metrics.jsonl','a') as f:f.write(json.dumps(log)+'\n')
            if val_rmse<best:
                best=val_rmse
                torch.save({'model':model_eval.state_dict(),'args':vars(a),'epoch':epoch},Path(a.out)/'best.pt')
        if distributed:dist.barrier()
    if distributed:dist.destroy_process_group()

if __name__=='__main__':run()
