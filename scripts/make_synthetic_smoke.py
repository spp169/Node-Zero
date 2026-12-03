"""Toy synthetic data ONLY for integration testing; never report predictive performance from it."""
from pathlib import Path
import numpy as np

def create(path, n, seed):
    rng=np.random.default_rng(seed)
    s,t,f,h,d=4,30,16,6,768
    market=rng.normal(0,.1,size=(n,s,t,f)).astype('float32')
    news=rng.normal(0,.1,size=(n,s,h,d)).astype('float32')
    news_mask=np.ones((n,s,h),dtype='bool')
    returns_1d=(.02*market[:,:,-1,0]+rng.normal(0,.01,(n,s))).astype('float32')
    returns_5d=(5*returns_1d+rng.normal(0,.02,(n,s))).astype('float32')
    reference_close=np.exp(rng.normal(4,.2,(n,s))).astype('float32')
    relation=np.zeros((s,s,3),dtype='float32')
    relation[:,:,2]=1-np.eye(s)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,market=market,news=news,news_mask=news_mask,
                        returns_1d=returns_1d,returns_5d=returns_5d,
                        reference_close=reference_close,relation=relation)

if __name__=='__main__':
    create('data/smoke/train.npz',64,1)
    create('data/smoke/val.npz',16,2)
    print('Generated synthetic smoke inputs. DO NOT use for scientific results.')
