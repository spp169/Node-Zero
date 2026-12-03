"""Read completed V7 metrics, do not use held-out test for model selection."""
import json
from pathlib import Path

runs=Path('runs')
print(f"{'RUN':<44} {'GPU':>4} {'EPOCH':>5} {'IC':>9} {'RMSE':>10} {'SPREAD':>10} {'TGT/SEC':>11} {'GiB':>7}")
for p in sorted(runs.glob('v7_*/metrics.jsonl')):
    rows=[json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not rows: continue
    val=[r for r in rows if r.get('val_daily_spearman_ic') is not None]
    if not val: continue
    best=max(val,key=lambda r:r['val_daily_spearman_ic'])
    steady=rows[1:] if len(rows)>1 else rows
    tgt=sum(r['train_valid_stock_targets'] for r in steady)
    secs=sum(r['train_epoch_seconds'] for r in steady)
    print(f"{p.parent.name:<44} {best['world_size']:>4} {best['epoch']:>5} {best['val_daily_spearman_ic']:>9.4f} {best['val_log_return_rmse']:>10.5f} {best['val_top10_bottom10_log_spread']:>10.5f} {tgt/secs:>11.1f} {max(r['peak_gpu_memory_gb'] for r in rows):>7.2f}")
