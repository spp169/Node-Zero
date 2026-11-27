"""Price dataset augmented with point-in-time indexed FinBERT vectors."""
import json
from pathlib import Path
import numpy as np
import torch
from nodezero_v6.dataset import V6PriceDataset

class V6NewsDataset(V6PriceDataset):
    def __init__(self,root,split,news_index='data/processed/v6_multimodal/news_index',use_news=True):
        super().__init__(root,split)
        self.use_news=bool(use_news)
        self.news_root=Path(news_index)
        meta=json.loads((self.news_root/'manifest.json').read_text())
        if meta['schema']!='v6_news_pit_v1':raise ValueError('Unexpected news index schema')
        self.k=int(meta['top_k'])
        self.article_indices=np.load(self.news_root/'article_indices.npy',mmap_mode='r')
        self.embeddings=np.load(self.news_root/'embeddings_f16.npy',mmap_mode='r')
        if self.article_indices.shape[:2] != self.eligible.shape: raise ValueError('News/date/asset shape mismatch')
        if self.article_indices.shape[2]!=self.k or self.embeddings.shape[1]!=768:raise ValueError('News shapes mismatch')
    def __getitem__(self,k):
        item=super().__getitem__(k)
        s=self.s
        news=np.zeros((s,self.k,768),dtype=np.float32)
        mask=np.zeros((s,self.k),dtype=np.bool_)
        if self.use_news:
            date_i=int(self.indices[k])
            ids=np.asarray(self.article_indices[date_i])
            valid=(ids>=0)&np.asarray(self.eligible[date_i],dtype=bool)[:,None]
            if valid.any():
                news[valid]=self.embeddings[ids[valid]].astype(np.float32)
                mask[valid]=True
        item['news']=torch.from_numpy(news)
        item['news_mask']=torch.from_numpy(mask)
        return item
