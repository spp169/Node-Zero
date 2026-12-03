"""Memory-mapped rolling windows over real V6 stock bars."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

class V6PriceDataset(Dataset):
    def __init__(self,root,split):
        self.root=Path(root);self.split=split
        self.meta=json.loads((self.root/'manifest.json').read_text())
        if self.meta['schema']!='v6_price_only_lazy_v1':raise ValueError('Unsupported V6 dataset')
        self.window=int(self.meta['window'])
        self.features=np.load(self.root/'features.npy',mmap_mode='r')
        self.eligible=np.load(self.root/'eligible.npy',mmap_mode='r')
        self.r1=np.load(self.root/'returns_1d.npy',mmap_mode='r')
        self.r5=np.load(self.root/'returns_5d.npy',mmap_mode='r')
        self.ref=np.load(self.root/'reference_close.npy',mmap_mode='r')
        self.indices=np.load(self.root/f'{split}_indices.npy',mmap_mode='r')
        self.s=self.features.shape[1]
        self.f=self.features.shape[2]
    def __len__(self):return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k]);start=i+1-self.window
        market=np.asarray(self.features[start:i+1]).transpose(1,0,2).copy()
        mask=np.asarray(self.eligible[i]).copy()
        # Invalid stocks must not offer any pre-IPO information to the model.
        market[~mask]=0
        return {'market':torch.from_numpy(market),
                'asset_mask':torch.from_numpy(mask),
                'returns_1d':torch.from_numpy(np.asarray(self.r1[i]).copy()),
                'returns_5d':torch.from_numpy(np.asarray(self.r5[i]).copy()),
                'reference_close':torch.from_numpy(np.asarray(self.ref[i]).copy())}
    @property
    def relation(self):return torch.from_numpy(np.load(self.root/'relation.npy'))
