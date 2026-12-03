from datetime import datetime,timezone,timedelta
import torch
import numpy as np
from nodezero_v2.price import log_returns_to_prices
from nodezero_v2.retrieval import Article,retrieve_asof

def test_price_conversion():
    p=log_returns_to_prices(torch.tensor([100.,200.]),torch.tensor([0.,np.log(1.1)]))
    assert torch.allclose(p,torch.tensor([100.,220.]),atol=1e-4)

def test_retrieval_no_future_leakage():
    t=datetime(2026,10,1,tzinfo=timezone.utc)
    older=Article('old',t-timedelta(days=1),t-timedelta(hours=1),'AAPL','historical', (1.,0.))
    delayed=Article('new',t-timedelta(hours=2),t+timedelta(hours=2),'AAPL','not yet available',(1.,0.))
    found=retrieve_asof([older,delayed],[1.,0.],t,k=2)
    assert [x['article'].article_id for x in found]==['old']
