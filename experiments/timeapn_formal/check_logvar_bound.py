"""Check opt-in bound equality in-range and stability under exp overflow."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from probts.model.nn.prob.COFE import transition_zNN
torch.manual_seed(123)
old=transition_zNN(4);new=transition_zNN(4);new.load_state_dict(old.state_dict());new.logvar_bound=20.
x=torch.randn(2,4);u=torch.randn(2,30,4);y=torch.randn(2,30,4)
a,da=old(x,u,y);b,db=new(x,u,y)
assert torch.equal(a,b) and torch.equal(da.covariance_matrix,db.covariance_matrix)
with torch.no_grad():
    old.fc_logvar.weight.zero_();old.fc_logvar.bias.fill_(100.)
    new.load_state_dict(old.state_dict())
assert not torch.isfinite(torch.exp(old.fc_logvar.bias)).all()
pred,dist=new(x,u,y)
loss=-dist.log_prob(torch.zeros_like(pred)).mean()
loss.backward()
assert torch.isfinite(loss)
assert all(torch.isfinite(p.grad).all() for p in new.parameters() if p.grad is not None)
assert torch.isfinite(dist.rsample()).all()
print('PASS: exact original in range; finite covariance, loss, samples and gradients for overflowing raw logvar.')
