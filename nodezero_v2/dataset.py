"""NPZ dataset for aligned supervised training.
Shapes: market [N,S,T,F], news [N,S,H,D], news_mask [N,S,H],
returns_1d/returns_5d/reference_close [N,S], relation [S,S,3].
Input files must already be chronologically partitioned WITHOUT leakage.
"""
import numpy as np
import torch
from torch.utils.data import Dataset

class NPZForecastDataset(Dataset):
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.data={k:z[k].copy() for k in z.files}
        required={'market','news','news_mask','returns_1d','returns_5d','reference_close','relation'}
        missing=required-set(self.data)
        if missing: raise ValueError(f'Missing fields: {sorted(missing)}')
        a=self.data
        n,s,t,f=a['market'].shape
        assert a['news'].shape[:2] == (n,s)
        assert a['news_mask'].shape == a['news'].shape[:3]
        assert a['returns_1d'].shape == a['returns_5d'].shape == a['reference_close'].shape == (n,s)
        assert a['relation'].shape == (s,s,3)
        if not np.isfinite(a['market']).all() or not np.isfinite(a['news']).all():
            raise ValueError('NaN in inputs')
        if not np.isfinite(a['reference_close']).all() or (a['reference_close']<=0).any():
            raise ValueError('Invalid reference prices')

    def __len__(self):return len(self.data['market'])
    def __getitem__(self,i):
        a=self.data
        return {k:torch.from_numpy(a[k][i]) for k in
                ('market','news','news_mask','returns_1d','returns_5d','reference_close')}
    @property
    def relation(self): return torch.from_numpy(self.data['relation'])
