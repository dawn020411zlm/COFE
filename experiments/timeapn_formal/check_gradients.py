"""Check same scalar objective and the intended mean-gradient paths."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import yaml
from experiments.timeapn_formal.model import FormalCOFE
torch.set_num_threads(4)
cfg=yaml.safe_load(Path('experiments/timeapn_formal/B2Full.yaml').read_text(encoding='utf-8-sig'))['model']['forecaster']['init_args']
cfg.update(target_dim=7,context_length=96,prediction_length=720,freq='h',lags_list=[1],mean_weight=0.)
x=torch.randn(2,96,7,device='cuda');y=torch.randn(2,720,7,device='cuda')
reference=None
for mode in ['both','none','mse']:
    torch.manual_seed(12);m=FormalCOFE(**cfg,mean_gradient=mode).cuda()
    torch.manual_seed(42)
    loss=m.loss(SimpleNamespace(past_target_cdf=x,future_target_cdf=y))
    if reference is None:reference=loss.detach()
    assert torch.allclose(loss,reference,atol=1e-6), (mode,loss,reference)
    loss.backward()
    for branch in [m.time_mean,m.wave_mean]:
        norm=sum(float(p.grad.abs().sum()) for p in branch.parameters() if p.grad is not None)
        assert (norm==0) if mode=='none' else (norm>0), (mode,norm)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.model.decoder_sigma.parameters())
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    # D2 minus D1 must equal exactly the forecast-MSE gradient into mean heads.
    if mode in ['none','mse']:
        m.zero_grad();torch.manual_seed(42)
        residual,mhat,_=m.factors(x)
        rec,prior,dist,_,_=m.forward(residual)
        mse=torch.nn.functional.mse_loss(dist.loc,y-mhat)
        expected=torch.autograd.grad(mse,list(m.time_mean.parameters()))
        m.zero_grad();torch.manual_seed(42)
        m.loss(SimpleNamespace(past_target_cdf=x,future_target_cdf=y)).backward()
        for p,g in zip(m.time_mean.parameters(),expected):
            if mode=='mse':assert torch.allclose(p.grad,g,atol=1e-6)
    print(mode,'PASS',float(loss),flush=True)
print('Gradient ablations preserve scalar losses; D1 blocks mean heads; D2 admits only forecast MSE (auxiliary disabled).')
