"""CPU correctness test. Run from the root of your Node-Zero repository."""
import torch
from nodezero_v7.model import NodeZeroV7, make_optimizer_v7, portfolio_loss


def main():
    torch.manual_seed(42)
    model=NodeZeroV7(market_features=16,news_features=768,hidden=32,heads=4,layers=2,max_history=16)
    market=torch.randn(2,10,12,16)
    news=torch.randn(2,10,3,768)
    mask=torch.zeros((2,10,3),dtype=torch.bool)
    rel=torch.zeros((10,10,3))
    eligible=torch.ones((2,10),dtype=torch.bool)
    eligible[:, -1]=False
    model.eval()
    with torch.no_grad():
        z=model(market,news,mask,rel,eligible)['return_1d']
        z2=model(market,news+100,mask,rel,eligible)['return_1d']
        assert torch.allclose(z,z2,atol=1e-7), 'Missing-news output depends on news inputs'
        mask[:,:,:]=True
        zz=model(market,news,mask,rel,eligible)['return_1d']
        assert not torch.allclose(z,zz), 'News gate has no effect'
    model.train()
    pred=model(market,news,mask,rel,eligible)
    y=torch.randn(2,10)*.025
    y5=torch.randn(2,10)*.05
    loss,details=portfolio_loss(pred,y,y5,eligible)
    assert torch.isfinite(loss)
    opt=make_optimizer_v7(model)
    loss.backward()
    assert model.price_projection.weight.grad is not None
    assert model.news_gate.weight.grad is not None
    opt.step()
    print('PASS: news masking, news gate, masked ranking loss, backward, optimizer')
    print('Synthetic loss:',float(loss),{k:float(v) for k,v in details.items()})

if __name__=='__main__': main()
