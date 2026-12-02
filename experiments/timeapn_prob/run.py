"""Paired ETTh1 interface and stochastic-reconstruction pilot."""
import argparse
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from mean_reference import ROOT, load_splits, windows, objective, scores, dump, local_mean
from model import Reconstruction, crps_loss, spectral_transform

VARIANTS = ['cofe', 'prior', 'prior_scale', 'mean_det', 'mean_no_revin',
            'mean_prob', 'ap_det', 'ap_independent', 'ap_prob']


def metrics(draws, y, audit):
    result = scores(draws, y)
    # Replace inherited synthetic-only (first four channels) variogram metric.
    terms = [np.mean((np.abs(y[:, 1:] - y[:, :-1])**.5 -
                      np.mean(np.abs(draws[:, :, 1:] - draws[:, :, :-1])**.5, 0))**2)]
    for i in range(y.shape[-1]):
        for j in range(i):
            terms.append(np.mean((np.abs(y[..., i] - y[..., j])**.5 -
                                  np.mean(np.abs(draws[..., i] - draws[..., j])**.5, 0))**2))
    result['variogram_p05'] = float(np.mean(terms))
    sd, mu = np.array(audit['train_std']), np.array(audit['train_mean'])
    raw_y = y * sd + mu
    result['NMAE_original_global'] = float(np.abs((draws.mean(0)-y)*sd).sum() /
                                           np.maximum(np.abs(raw_y).sum(), 1e-8))
    return result


@torch.no_grad()
def predict(model, x, count, seed, device):
    model.eval()
    # Validation/test never change the subsequent training random stream.
    devices = [torch.cuda.current_device()] if device.startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        chunks = [model.sample(torch.from_numpy(x[i:i+32]).to(device), count).cpu().numpy()
                  for i in range(0, len(x), 32)]
    return np.concatenate(chunks, axis=1)


@torch.no_grad()
def mean_diagnostics(model, x, y, args, audit, seed):
    model.eval()
    residuals, means, truths, lasts = [], [], [], []
    devices = [torch.cuda.current_device()] if args.device.startswith('cuda') else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(800000 + seed)
        for i in range(0, len(x), 32):
            xb, yb = [torch.from_numpy(a[i:i+32]).to(args.device) for a in (x,y)]
            mx = local_mean(xb, args.mean_window)
            my = local_mean(torch.cat((xb, yb), 1), args.mean_window)[:, args.context:]
            residuals.append(model.core.sample(xb-mx, args.samples).cpu().numpy())
            means.append(model.mean(xb,mx).cpu().numpy())
            truths.append(my.cpu().numpy())
            lasts.append(mx[:, -1:].expand_as(yb).cpu().numpy())
    r = np.concatenate(residuals, 1)
    m, truth, last = [np.concatenate(a) for a in (means,truths,lasts)]
    return {'predicted_mean_MSE': float(np.mean((m-truth)**2)),
            'last_value_mean_MSE': float(np.mean((last-truth)**2)),
            'same_residual_predicted': metrics(r+m[None], y, audit),
            'same_residual_last': metrics(r+last[None], y, audit),
            'ORACLE_future_mean_not_deployable': metrics(r+truth[None], y, audit)}


def run(args):
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    values, starts, audit = load_splits(args.csv, args.context, args.horizon)
    data = {k: windows(values, s, args.context, args.horizon) for k,s in starts.items()}
    tx, ty = data['train']
    selected = np.sort(np.random.default_rng(2810).choice(len(tx), min(args.train_windows,len(tx)), replace=False))
    tx, ty = tx[selected], ty[selected]
    vx, vy = data['val']; ex, ey = data['test']
    config = dict(seq_len=args.context, pred_len=args.horizon, patch_len=24,
                  multistep=True, dynamic_dim=128, hidden_layers=2, hidden_dim=256,
                  n_vars=values.shape[1], d_model=128, d_ff=256, e_layers=1,
                  dropout=.1, activation='relu', n_heads=8, factor=3, sample_schedule=10)
    source_paths = [Path(__file__), Path(__file__).with_name('model.py'),
                    Path(__file__).with_name('mean_reference.py'),
                    ROOT/'experiments/candidate_a/common.py', ROOT/'probts/model/nn/prob/COFE.py']
    manifest = dict(args=vars(args), model=config, data_audit=audit,
                    data_sha256=hashlib.sha256(Path(args.csv).read_bytes()).hexdigest(),
                    train_indices_sha256=hashlib.sha256(selected.tobytes()).hexdigest(),
                    git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
                    git_status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True).strip(),
                    source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
                    timeapn_reference='https://github.com/y563642-max/timeapn/tree/59145a5d38cd3854d72508a4bba6ff75b3c7e26e',
                    torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                    protocol='pilot: train-only standardization, 2048 windows by default, validation CRPS checkpoint; no test selection')
    dump(out/'manifest.json',manifest)
    results=[]
    for seed in args.seeds:
        for variant in args.variants:
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            model=Reconstruction(SimpleNamespace(**config),variant,args.mean_window).to(args.device)
            opt=torch.optim.Adam(model.parameters(),lr=args.lr)
            name=f'{variant}_s{seed}'; best=float('inf'); best_epoch=0
            start=time.time()
            for epoch in range(args.epochs):
                model.train()
                order=np.random.default_rng(seed*1000+epoch).permutation(len(tx))
                total=[]
                for begin in range(0,len(order),args.batch):
                    ids=order[begin:begin+args.batch]
                    xb,yb=[torch.from_numpy(a[ids]).to(args.device) for a in (tx,ty)]
                    opt.zero_grad(set_to_none=True)
                    if model.use_mean:
                        mx=local_mean(xb,args.mean_window)
                        my=local_mean(torch.cat((xb,yb),1),args.mean_window)[:,args.context:]
                        base,_=objective(model.core,xb-mx,yb-my,'M2_full')
                        mean_mse=F.mse_loss(model.mean(xb,mx),my)
                        # Original-space proper score propagates factor uncertainty.
                        draws=model(xb,args.train_samples)
                        loss=base+mean_mse+crps_loss(draws,yb)
                    else:
                        loss,_=objective(model.core,xb,yb,'M2_full')
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite loss: {name}, {epoch}')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
                    opt.step();total.append(float(loss.detach()))
                draws=predict(model,vx,args.val_samples,700000+seed,args.device)
                val=scores(draws,vy)['CRPS']
                row=dict(name=name,epoch=epoch+1,val_CRPS=val,loss=float(np.mean(total)),seconds=time.time()-start)
                with (out/'epochs.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps(row),flush=True)
                if val<best:
                    best,best_epoch=val,epoch+1
                    torch.save(model.state_dict(),out/f'{name}.pt')
            model.load_state_dict(torch.load(out/f'{name}.pt',map_location=args.device,weights_only=True))
            draws=predict(model,ex,args.samples,800000+seed,args.device)
            result=dict(name=name,variant=variant,seed=seed,best_epoch=best_epoch,
                        best_val_CRPS=best,metrics=metrics(draws,ey,audit),seconds=time.time()-start,
                        parameters=sum(p.numel() for p in model.parameters()),
                        n_train=len(tx),n_val=len(vx),n_test=len(ex))
            # Save a small complete trajectory ensemble for checking uncertainty.
            np.savez_compressed(out/f'{name}_examples.npz',samples=draws[:,:4],target=ey[:4])
            if model.use_mean:
                result['mean_diagnostics']=mean_diagnostics(model,ex,ey,args,audit,seed)
            if model.stochastic:
                model.stochastic=False
                deterministic=predict(model,ex,args.samples,800000+seed,args.device)
                result['same_checkpoint_factor_noise_off']=metrics(deterministic,ey,audit)
                model.stochastic=True
            dump(out/f'{name}.json',result);results.append(result)
            dump(out/'summary.json',results)
            print('RESULT',name,json.dumps(result['metrics']),flush=True)
            del model,opt,draws
            if torch.cuda.is_available():torch.cuda.empty_cache()
    dump(out/'DONE.json',dict(complete=True,fits=len(results)))


def check(args):
    torch.set_num_threads(2)
    cfg=SimpleNamespace(seq_len=96,pred_len=96,patch_len=24,multistep=True,
                        dynamic_dim=128,hidden_layers=2,hidden_dim=256,n_vars=7,
                        d_model=128,d_ff=256,e_layers=1,dropout=.1,activation='relu',
                        n_heads=8,factor=3,sample_schedule=10)
    x=torch.randn(2,96,7,device=args.device)
    y=torch.randn_like(x)
    for variant in VARIANTS:
        torch.manual_seed(1)
        model=Reconstruction(cfg,variant).to(args.device)
        loss,_=objective(model.core,model.input(x),y,'M2_full')
        samples=model(x,12)
        assert samples.shape==(12,2,96,7) and torch.isfinite(samples).all()
        if model.use_mean:loss=loss+crps_loss(samples,y)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        if model.stochastic:
            assert model.factor[-1].weight.grad is not None
            assert model.factor[-1].weight.grad.abs().sum()>0
        if variant=='prior_scale':
            model.eval()
            model.core.encode(x)
            z=torch.zeros(2,4,128,device=args.device)
            _,d1=model.core.decode(z,z)
            model.core.revin.mean=model.core.revin.mean+10
            _,d2=model.core.decode(z,z)
            assert torch.allclose(d1.scale,d2.scale)
            assert torch.allclose(d2.loc-d1.loc,torch.full_like(d1.loc,10),atol=1e-5)
        print('CHECK',variant,'PASS',flush=True)
    draws=torch.randn(4,2,96,7,device=args.device)
    zero=torch.zeros(4,2,7,device=args.device)
    assert torch.allclose(draws,spectral_transform(draws,zero,zero),atol=1e-5)
    # With odd H, integer phase shift equals a circular time displacement.
    odd=draws[:,:,:95]
    assert torch.allclose(spectral_transform(odd,zero,zero+2),torch.roll(odd,2,-2),atol=1e-5)
    assert torch.allclose(crps_loss(y.unsqueeze(0),y),torch.zeros((),device=args.device))
    print('ALL_CHECKS_PASSED',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    p.add_argument('--csv',default='/212026085405005/COFE/datasets/ETT-small/ETTh1.csv')
    p.add_argument('--out',default='runs/timeapn_prob_etth1')
    p.add_argument('--variants',nargs='+',choices=VARIANTS,default=VARIANTS)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2])
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--train-windows',type=int,default=2048)
    p.add_argument('--context',type=int,default=96)
    p.add_argument('--horizon',type=int,default=96)
    p.add_argument('--mean-window',type=int,default=25)
    p.add_argument('--batch',type=int,default=64)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--train-samples',type=int,default=8)
    p.add_argument('--val-samples',type=int,default=50)
    p.add_argument('--samples',type=int,default=100)
    p.add_argument('--device',default='cuda')
    args=p.parse_args()
    check(args) if args.check else run(args)
