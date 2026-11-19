"""Inspect Experiment 011 without changing or exposing reserved labels."""
import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--root', default=None, help='Path to old lowercase node-zero directory')
a = p.parse_args()
root = Path(a.root) if a.root else Path.home() / 'unused'
if a.root is None:
    import os
    root = Path(os.environ['SCRATCH']) / 'node-zero'
base = root / 'data/processed/multimodal/exp011'
for split in ('train','val','test'):
    path = base / f'multimodal_{split}_normalized.npz'
    with np.load(path, allow_pickle=False) as z:
        print('\n', split, str(path))
        for key in z.files:
            v=z[key]
            print(' ',key, v.shape, str(v.dtype), 'sample=',repr(v.flat[0])[:100] if v.size and key in ('stocks','dates') else '')
