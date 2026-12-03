"""Structural GPU checks, not performance runs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from types import SimpleNamespace
import torch
import yaml
from experiments.timeapn_formal.model import FormalCOFE,rotate,wave_mean,smooth
from probts.model.forecaster.prob_forecaster.COFE import COFEModel

torch.set_num_threads(4)
root=Path(__file__).resolve().parents[2]
cfg=yaml.safe_load((root/'config/ltsf/etth1/COFE.yaml').read_text())['model']['forecaster']['init_args']
cfg.update(target_dim=7,context_length=96,prediction_length=720,freq='h',lags_list=[1])
x=torch.randn(2,96,7,device='cuda');y=torch.randn(2,720,7,device='cuda')
for variant in ['B1','B2','B3','B4','C1','C2']:
    torch.manual_seed(12)
    m=FormalCOFE(**cfg,variant=variant).cuda()
    if variant.startswith('C'):
        torch.manual_seed(12);ref=COFEModel(**cfg).cuda()
        assert all(torch.equal(v,ref.state_dict()[k]) for k,v in m.state_dict().items())
    loss=m.loss(SimpleNamespace(past_target_cdf=x,future_target_cdf=y));loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
    m.eval()
    batch=SimpleNamespace(past_target_cdf=x,future_target_cdf=y)
    torch.manual_seed(42);s=m.forecast(batch,100)
    batch.future_target_cdf=y*100
    torch.manual_seed(42);s2=m.forecast(batch,100)
    assert s.shape==(2,100,720,7) and torch.isfinite(s).all()
    assert torch.equal(s,s2),'Forecast uses future labels'
    if variant.startswith('B'):
        r,mean,_,_=m.decompose(x)
        assert torch.allclose(r+mean,x,atol=1e-6)
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in m.time_mean.parameters())
    else:
        if variant=='C2':
            m.train();ref.train()
            torch.manual_seed(16);a=m(x)
            torch.manual_seed(16);b=ref(x)
            assert torch.equal(a[2].loc,b[2].loc) and torch.equal(a[2].scale,b[2].scale)
        else:
            m.eval();m.model.encode(x)
            rec=torch.zeros(2,4,128,device='cuda');pred=torch.zeros(2,30,128,device='cuda')
            _,a=m.model.decode(rec,pred);m.model.revin.mean+=5;_,b=m.model.decode(rec,pred)
            assert torch.equal(a.scale,b.scale)
    print(variant,'PASS',float(loss),flush=True)
z=torch.randn(2,100,720,7,device='cuda')
phase=torch.zeros(2,361,7,device='cuda')
assert torch.allclose(z,rotate(z,phase),atol=2e-6)
# Explicitly document circular boundary behavior with an end impulse.
imp=torch.zeros(1,721,1,device='cuda');imp[:,-1]=1
freq=torch.fft.rfftfreq(721,device='cuda')
rot=rotate(imp,(-2*torch.pi*freq)[None,:,None])
assert torch.allclose(rot,torch.roll(imp,1,1),atol=2e-6)
constant=torch.ones(2,96,7,device='cuda')
assert torch.allclose(wave_mean(constant),constant,atol=1e-6)
print('ALL_FORMAL_CHECKS_PASSED; circular boundary effect explicitly verified',flush=True)
