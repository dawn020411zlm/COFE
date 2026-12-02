"""Candidate A: controlled, paired history-only conditioning experiment."""
import argparse, copy, hashlib, json, os, random, subprocess, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from common import COFEVAE, generate, scores, objective, forecast, representations, dump

CONFIG = dict(seq_len=128, pred_len=24, patch_len=8, multistep=True,
              dynamic_dim=128, hidden_layers=2, hidden_dim=256, n_vars=4,
              d_model=128, d_ff=256, e_layers=1, dropout=.1, activation='relu',
              n_heads=8, factor=3, sample_schedule=10)
CONDITIONS = ['none', 'phase_low', 'phase_high', 'amplitude', 'noise']
VARIANTS = ['original', 'wide', 'spectral', 'phase']

def dataset(n, seed, condition, mix):
    z, events = generate(n, seed, 'S1')
    rng = np.random.default_rng(seed+900000)
    # Same factors, innovations, channel delays and random numbers in all scenes.
    rate = rng.uniform(-1, 1, (n, 1, 2))
    t = np.arange(152)[None, :, None]
    strength = {'phase_low': .025, 'phase_high': .075}.get(condition, 0.)
    theta = strength * rate * (t + .002*t*t)
    pair = z.reshape(n, 152, 2, 2)
    co, si = np.cos(theta), np.sin(theta)
    rotated = np.stack([co*pair[...,0]-si*pair[...,1], si*pair[...,0]+co*pair[...,1]], -1)
    amp = np.exp(.6*rate*(t-64)/128) if condition == 'amplitude' else np.ones_like(theta)
    observed_factors = (rotated*amp[...,None]).reshape(n,152,4).astype('float32')
    eps = rng.normal(size=(n,152,4)).astype('float32')
    x = observed_factors @ mix.T + (.20 if condition=='noise' else .02)*eps
    return dict(x=x[:,:128].copy(), y=x[:,128:].copy(), z=z,
                observed_factors=observed_factors, events=events)

class Conditioned(COFEVAE):
    def __init__(self, config, mode):
        super().__init__(config)
        self.mode = mode
        self.conditioner = nn.Sequential(nn.Linear(32,32),nn.ReLU(),nn.Linear(32,128))
        self.encoder.register_forward_hook(self.inject)
    def inject(self, module, args, output):
        return output + self.conditioner(self.features)[:,None,:]
    def encode(self, x):
        # Fixed bands (periods 64 and 8) are part of the synthetic protocol.
        # No true state, future values, or per-trajectory drift rates are used.
        v = (x-x.mean(1,keepdim=True))/(x.std(1,keepdim=True)+1e-5)
        t = torch.arange(128,device=x.device,dtype=x.dtype)
        freq = x.new_tensor([1/64,1/8])
        basis = torch.exp(-2j*torch.pi*t[:,None]*freq[None,:])
        a = torch.einsum('btc,tf->bcf',v[:,:64].to(basis.dtype),basis[:64])/64
        b = torch.einsum('btc,tf->bcf',v[:,64:].to(basis.dtype),basis[64:])/64
        aa, bb = a.abs(), b.abs()
        if self.mode == 'phase':
            ua, ub = a/(aa+1e-5), b/(bb+1e-5)
            delta = ub*ua.conj()
            gate = torch.minimum(aa,bb)/(torch.minimum(aa,bb)+.1)
            f = torch.stack([ub.real*gate,ub.imag*gate,delta.real*gate,delta.imag*gate],-1)
        else:
            f = torch.stack([torch.log1p(aa),torch.log1p(bb),torch.log1p((a+b).abs()),
                             (bb-aa)/(bb+aa+1e-5)],-1)
        self.features = f.flatten(1).to(x.dtype)
        return super().encode(x)

def count(model): return sum(p.numel() for p in model.parameters())

def make_model(mode, seed):
    torch.manual_seed(seed)
    model = Conditioned(SimpleNamespace(**CONFIG),mode) if mode in ['phase','spectral'] else COFEVAE(SimpleNamespace(**CONFIG))
    if mode == 'wide':
        # Widen only the observation encoder. Choose nearest parameter budget.
        added = 32*32+32+32*128+128
        base = model.encoder
        width = 256 + round(added/(base.f_in+base.f_out+1))
        from probts.model.nn.prob.COFE import MLP
        model.encoder = MLP(base.f_in,base.f_out,hidden_dim=width,hidden_layers=2,activation='relu')
    return model

def block_probe(model, train, test, device):
    fs = [representations(model,d['x'],device) for d in [train,test]]
    out = {}
    # OLS whole-block probes permit within-block linear mixing; no coordinate matching.
    # Fit on train trajectories only, evaluate on independent test trajectories.
    for target in ['z','observed_factors']:
        table=[]
        for branch in range(2):
            row=[]
            a,b=[f[:,branch].reshape(-1,4).astype('float64') for f in fs]
            a=np.column_stack([np.ones(len(a)),a]); b=np.column_stack([np.ones(len(b)),b])
            for factor in range(2):
                u,v=[d[target][:,:24,2*factor:2*factor+2].reshape(-1,2).astype('float64') for d in [train,test]]
                coef=np.linalg.lstsq(a,u,rcond=1e-9)[0]
                r2=1-((v-b@coef)**2).sum()/((v-v.mean(0))**2).sum()
                row.append(float(r2))
            table.append(row)
        out[target]={'R2_matrix':table,'assigned_R2':(table[0][0]+table[1][1])/2,
                     'best_assignment_R2':max(table[0][0]+table[1][1],table[0][1]+table[1][0])/2}
    return out

def checks():
    q,_=np.linalg.qr(np.random.default_rng(5).normal(size=(4,4)))
    d=dataset(8,11,'phase_high',q.astype('float32'))
    torch.set_num_threads(2)
    counts={}
    for mode in VARIANTS:
        m=make_model(mode,0); counts[mode]=count(m)
        x=torch.from_numpy(d['x']); y=torch.from_numpy(d['y'])
        loss,_=objective(m,x,y,'M2_full'); loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        if mode in ['phase','spectral']:
            assert m.conditioner[-1].weight.grad.abs().sum()>0
        m.eval(); s=m.sample(x,20); assert s.shape==(20,8,24,4) and torch.isfinite(s).all()
    a=dataset(8,11,'none',q); b=dataset(8,11,'phase_high',q)
    assert np.array_equal(a['z'],b['z'])
    assert np.allclose(np.linalg.norm(a['observed_factors'].reshape(8,152,2,2),axis=-1),
                       np.linalg.norm(b['observed_factors'].reshape(8,152,2,2),axis=-1),atol=1e-6)
    assert abs(counts['wide']-counts['phase'])/counts['phase'] < .002
    print('CHECKS_PASSED',json.dumps(counts),flush=True)

def run(args):
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False
    mix,_=np.linalg.qr(np.random.default_rng(1).normal(size=(4,4))); mix=mix.astype('float32')
    manifest=dict(args=vars(args),config=CONFIG,torch=torch.__version__,mix=mix.tolist(),
                  git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  source_sha256=hashlib.sha256(Path('probts/model/nn/prob/COFE.py').read_bytes()).hexdigest(),
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'manifest.json',manifest)
    for seed in args.seeds:
      for scene in args.conditions:
        data=[dataset(n,10000*seed+100+i,scene,mix) for i,n in enumerate([args.train,args.val,args.test])]
        for mode in args.variants:
            name=f'{scene}_{mode}_s{seed}'; resultfile=out/(name+'.json')
            if resultfile.exists(): continue
            start=time.time(); random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model=make_model(mode,seed).to(args.device)
            opt=torch.optim.Adam(model.parameters(),lr=.001)
            x=torch.from_numpy(data[0]['x']).to(args.device); y=torch.from_numpy(data[0]['y']).to(args.device)
            best=float('inf'); bestepoch=0
            for ep in range(args.epochs):
                model.train(); order=np.random.default_rng(seed*1000+ep).permutation(len(x)); losses=[]
                for j in range(0,len(order),args.batch):
                    ix=order[j:j+args.batch]; opt.zero_grad(set_to_none=True)
                    loss,parts=objective(model,x[ix],y[ix],'M2_full')
                    if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite: {name}, {ep}')
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),.5); opt.step(); losses.append(parts)
                pred=forecast(model,data[1]['x'],args.val_samples,args.device,700000+seed)
                val=scores(pred,data[1]['y'])['CRPS']
                record=dict(run=name,epoch=ep+1,val_CRPS=val,train={k:float(np.mean([l[k] for l in losses])) for k in losses[0]})
                with (out/(name+'.jsonl')).open('a') as f: f.write(json.dumps(record)+'\n')
                print(name,'epoch',ep+1,'val_CRPS',round(val,6),flush=True)
                if val<best:
                    best=val; bestepoch=ep+1
                    torch.save(model.state_dict(),out/(name+'.pt'))
            model.load_state_dict(torch.load(out/(name+'.pt'),map_location=args.device,weights_only=True))
            pred=forecast(model,data[2]['x'],args.samples,args.device,800000+seed)
            result=dict(name=name,seed=seed,condition=scene,variant=mode,parameters=count(model),
                        best_epoch=bestepoch,val_CRPS=best,metrics=scores(pred,data[2]['y']),
                        probes=block_probe(model,data[0],data[2],args.device),seconds=time.time()-start)
            dump(resultfile,result); print('RESULT',json.dumps(result),flush=True)
            del model,opt,x,y,pred; torch.cuda.empty_cache()
    dump(out/'DONE.json',{'complete':True})

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true'); p.add_argument('--out',default='runs/candidate_a')
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]); p.add_argument('--conditions',nargs='+',default=CONDITIONS)
    p.add_argument('--variants',nargs='+',default=VARIANTS); p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--train',type=int,default=1024); p.add_argument('--val',type=int,default=256); p.add_argument('--test',type=int,default=512)
    p.add_argument('--batch',type=int,default=64); p.add_argument('--samples',type=int,default=200); p.add_argument('--val-samples',type=int,default=50)
    p.add_argument('--device',default='cuda'); args=p.parse_args()
    checks() if args.check else run(args)
