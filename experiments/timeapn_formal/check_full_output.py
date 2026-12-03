"""Verify full-output equivalence, gradient flow and unchanged initialization."""
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
import yaml
from torch.distributions import Normal
from experiments.timeapn_formal.model import FormalCOFE
torch.set_num_threads(4)
cfg=yaml.safe_load(Path('experiments/timeapn_formal/B2.yaml').read_text())['model']['forecaster']['init_args']
cfg.update(target_dim=7,context_length=96,prediction_length=720,freq='h',lags_list=[1])
torch.manual_seed(12); old=FormalCOFE(**cfg).cuda()
torch.manual_seed(12); new=FormalCOFE(**cfg,full_output_loss=True).cuda()
assert all(torch.equal(v,new.state_dict()[k]) for k,v in old.state_dict().items())
x=torch.randn(2,96,7,device='cuda'); y=torch.randn(2,720,7,device='cuda')
r,m,_=new.factors(x)
_,_,dist,_,_=new.model(r)
nll=-dist.log_prob(y-m).mean()
direct=-Normal(dist.loc+m,dist.scale).log_prob(y).mean()
assert torch.allclose(nll,direct,atol=1e-6)
nll.backward()
for branch in [new.time_mean,new.wave_mean,new.model.decoder_sigma]:
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in branch.parameters())
new.zero_grad(); new.mean_weight=0
loss=new.loss(SimpleNamespace(past_target_cdf=x,future_target_cdf=y));loss.backward()
assert torch.isfinite(loss)
assert all(torch.isfinite(p.grad).all() for p in new.parameters() if p.grad is not None)
assert any(p.grad is not None and p.grad.abs().sum()>0 for p in new.time_mean.parameters())
new.eval();old.eval();batch=SimpleNamespace(past_target_cdf=x,future_target_cdf=y)
torch.manual_seed(42);a=new.forecast(batch,100)
torch.manual_seed(42);b=old.forecast(batch,100)
assert torch.equal(a,b)
batch.future_target_cdf=y*100
torch.manual_seed(42);c=new.forecast(batch,100)
assert torch.equal(a,c)
print('PASS: translated NLL equivalence, both-branch gradients without auxiliary MSE, identical initialization/inference, no leakage')
