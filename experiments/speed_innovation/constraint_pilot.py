"""Comparison-loss audit: original, equation 13, explicit margin, and no comparison.

Derived from pilot.py; architecture, data and training protocol remain unchanged.

Run from repository root: python experiments/speed_innovation/pilot.py --out PATH
Truth is used only by the generator, oracle, and post-training probes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from probts.model.nn.prob.COFE import COFEVAE


def dump(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def dynamics(condition):
    qs = np.array([.05, 1.] if condition == 'S1' else [1., .05])
    angles = 2 * np.pi / np.array([64., 8.])
    rotations = np.array([[[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]] for a in angles])
    return qs, .98 * rotations


def generate(n, seed, condition, context=128, horizon=24):
    rng = np.random.default_rng(seed)
    q, a = dynamics(condition)
    z = np.zeros((n, 2, 2))
    zs, bs = [], []
    # Paired random numbers across S1/S2; independent seeds across splits.
    for t in range(1000 + context + horizon):
        b = rng.random((n, 2)) < q
        eps = rng.standard_normal((n, 2, 2))
        eps *= ((b + .01 * (~b)) * np.sqrt(1 - .98**2) / np.sqrt(q + (1-q)*.01**2))[..., None]
        z = np.einsum('kij,nkj->nki', a, z) + eps
        if t >= 1000:
            zs.append(z.copy().reshape(n, 4))
            bs.append(b.copy())
    truth = np.stack(zs, axis=1).astype('float32')
    events = np.stack(bs, axis=1)
    return truth, events


def oracle(last_x, qmat, condition, samples, horizon, seed):
    rng = np.random.default_rng(seed)
    qs, a = dynamics(condition)
    z = np.broadcast_to((last_x @ qmat).reshape(len(last_x), 2, 2),
                        (samples, len(last_x), 2, 2)).copy()
    out = []
    for _ in range(horizon):
        b = rng.random(z.shape[:-1]) < qs
        eps = rng.standard_normal(z.shape)
        eps *= ((b + .01*(~b))*np.sqrt(1-.98**2)/np.sqrt(qs+(1-qs)*.01**2))[..., None]
        z = np.einsum('kij,snkj->snki', a, z) + eps
        out.append(z.reshape(samples, len(last_x), 4) @ qmat.T)
    return np.stack(out, axis=2).astype('float32')


def scores(samples, y):
    # Empirical ensemble CRPS, including diagonal pairs (same estimator for all).
    s = np.sort(samples, axis=0)
    m = len(s)
    coef = (2*np.arange(1, m+1)-m-1).reshape(m, 1, 1, 1)
    crps = np.mean(np.abs(samples-y), axis=0) - np.sum(coef*s, axis=0)/m**2
    result = {'CRPS': float(crps.mean()), 'MAE': float(np.abs(samples.mean(0)-y).mean()),
              'CRPS_by_horizon': crps.mean((0, 2)).tolist()}
    for level in [.5, .8, .9, .95]:
        alpha = 1-level
        lo, hi = np.quantile(samples, [alpha/2, 1-alpha/2], axis=0)
        width = hi-lo
        key = str(round(level*100))
        result['coverage'+key] = float(((y >= lo) & (y <= hi)).mean())
        result['width'+key] = float(width.mean())
        result['interval_score'+key] = float((width+2/alpha*(np.maximum(lo-y, 0)+np.maximum(y-hi, 0))).mean())
    # Fixed joint pairs: adjacent time points and all contemporaneous variable pairs.
    differences = [((y[:, 1:]-y[:, :-1]), (samples[:, :, 1:]-samples[:, :, :-1]))]
    differences += [(y[..., i]-y[..., j], samples[..., i]-samples[..., j]) for i in range(4) for j in range(i)]
    result['variogram_p05'] = float(np.mean([np.mean((np.abs(a)**.5-np.mean(np.abs(b)**.5, axis=0))**2) for a, b in differences]))
    # Independent disjoint pairs give a linear-cost energy-score estimate.
    flat = samples.reshape(m, len(y), -1)
    result['energy_score'] = float((np.linalg.norm(flat-y.reshape(len(y), -1), axis=-1).mean(0)
                                    -.5*np.linalg.norm(flat[:m//2]-flat[m//2:2*(m//2)], axis=-1).mean(0)).mean())
    return result


def objective(model, x, y, variant):
    rec, prior, post, rs, rf = model(x)
    ss = torch.sigmoid(10*(1e-5-rs.abs())).mean()
    sf = torch.sigmoid(10*(1e-5-rf.abs())).mean()
    sparse = 1-ss
    difference = sf-ss if variant == 'C2_equation13' else ss-sf
    if variant == 'C3_margin_hinge':
        comparison = F.relu(.2+sf-ss)
        active = (ss-sf < .2).float()
    else:
        comparison = torch.maximum(difference, ss.new_tensor(.2))
        active = (difference > .2).float()
    gradients = torch.autograd.grad(comparison, (rs, rf), retain_graph=True)
    comparison_gradient_norm = torch.sqrt(sum(g.square().sum() for g in gradients))
    mse = F.mse_loss(rec, x)+F.mse_loss(post.loc, y)
    nll = -post.log_prob(y).mean()
    var = prior.variance
    kl = .5*(var+prior.loc.square()-1-var.log()).sum(-1).mean()
    wl = .01
    wc = 0. if variant == 'C0_no_comparison' else .1
    total = mse+(nll if nll < 100 else nll*0)+.01*kl+wl*sparse+wc*comparison
    parts = dict(loss=total, mse=mse, nll=nll, kl=kl, sparse=sparse, comparison=comparison,
                 sparsity_s=ss, sparsity_f=sf, comparison_active=active, comparison_gradient_norm=comparison_gradient_norm, weighted_comparison_gradient_norm=wc*comparison_gradient_norm, sparsity_gap=ss-sf,
                 nll_active=(nll < 100).float(), logvar_min=var.log().min(), logvar_max=var.log().max(),
                 sigma_p50=post.scale.median(), sigma_max=post.scale.max(),
                 revin_weight_min=model.revin.affine_weight.min(), revin_weight_max=model.revin.affine_weight.max())
    return total, {k: float(v.detach()) for k, v in parts.items()}


@torch.no_grad()
def forecast(model, x, samples, device, seed):
    torch.manual_seed(seed)
    model.eval()
    return np.concatenate([model.sample(torch.from_numpy(x[i:i+32]).to(device), samples).cpu().numpy()
                           for i in range(0, len(x), 32)], axis=1)


@torch.no_grad()
def representations(model, x, device):
    outputs = []
    captured = []
    hook = model.estimatenoise.register_forward_pre_hook(lambda module, args: captured.append(args[0].detach().cpu().numpy()))
    try:
        model.eval()
        for i in range(0, len(x), 64):
            captured.clear()
            model.encode(torch.from_numpy(x[i:i+64]).to(device))
            outputs.append(np.stack(captured, axis=1))
    finally:
        hook.remove()
    return np.concatenate(outputs)


def probes(model, datasets, device, horizon):
    # Official z_s/z_f slicing selects FIRST pred_len history positions here.
    features = [representations(model, d['x'], device) for d in datasets]
    result = {}
    for branch in range(2):
        fs = [f[:, branch].reshape(-1, 4) for f in features]
        for factor in range(2):
            ys = [d['z'][:, :horizon, factor*2:factor*2+2].reshape(-1, 2) for d in datasets]
            probe = make_pipeline(StandardScaler(), Ridge(alpha=1.))
            probe.fit(fs[0], ys[0])
            key = f'branch_{branch}_factor_{factor}'
            result[key] = {'linear_R2': float(r2_score(ys[1], probe.predict(fs[1]))),
                           'feature_variance': features[1][:, branch].var((0, 1)).tolist()}
            labels = [d['events'][:, :horizon, factor].reshape(-1) for d in datasets]
            if all(len(np.unique(l)) == 2 for l in labels):
                classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200, random_state=0))
                classifier.fit(fs[0], labels[0])
                pred = classifier.predict_proba(fs[1])[:, 1]
                result[key].update(event_AUROC=float(roc_auc_score(labels[1], pred)),
                                   event_AUPRC=float(average_precision_score(labels[1], pred)),
                                   event_prevalence=float(labels[1].mean()))
    return result


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    qmat, _ = np.linalg.qr(np.random.default_rng(args.data_seed).normal(size=(4, 4)))
    qmat = qmat.astype('float32')
    config = dict(seq_len=128, pred_len=24, patch_len=8, multistep=True, dynamic_dim=128,
                  hidden_layers=2, hidden_dim=256, n_vars=4, d_model=128, d_ff=256,
                  e_layers=1, dropout=.1, activation='relu', n_heads=8, factor=3, sample_schedule=10)
    source = ROOT/'probts/model/nn/prob/COFE.py'
    manifest = dict(args=vars(args), model=config, q_matrix=qmat.tolist(),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    torch=torch.__version__, numpy=np.__version__, python=sys.version,
                    architecture_note='Unchanged upstream COFE: 128-dimensional internal state; two 4D regularization views, NOT two 2D encoders.')
    try:
        manifest['git_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        manifest['git_commit'] = 'unavailable; verify source and runner hashes'
    dump(out/'manifest.json', manifest)
    all_results = {}
    for condition in ['S1', 'S2']:
        data = []
        audit = {}
        for idx, (split, n) in enumerate([('train', args.train), ('val', args.val), ('test', args.test)]):
            z, events = generate(n, args.data_seed*100+idx, condition)
            x = z @ qmat.T
            data.append(dict(x=x[:, :128].copy(), y=x[:, 128:].copy(), z=z, events=events))
            audit[split] = dict(factor_variance=z.var((0, 1)).tolist(), event_rate=events.mean((0, 1)).tolist(),
                                sha256=hashlib.sha256(x.tobytes()).hexdigest())
            assert np.isfinite(x).all() and np.allclose(x @ qmat, z, atol=2e-6)
        dump(out/f'{condition}_data_audit.json', audit)
        tr, va, te = data
        qs, _ = dynamics(condition)
        assert np.max(np.abs(np.array(audit['train']['event_rate'])-qs)) < .01
        assert np.max(np.abs(np.array(audit['train']['factor_variance'])-1)) < .2
        print(condition, 'DATA_CHECK_PASSED', audit['train'], flush=True)
        reference = oracle(te['x'][:, -1], qmat, condition, args.samples, 24, 9000)
        all_results[condition] = {'Oracle': scores(reference, te['y'])}
        del reference
        for variant in ['C0_no_comparison', 'C1_original', 'C2_equation13', 'C3_margin_hinge']:
            run_dir = out/condition/variant
            run_dir.mkdir(parents=True)
            torch.manual_seed(args.train_seed)
            np.random.seed(args.train_seed)
            random.seed(args.train_seed)
            model = COFEVAE(SimpleNamespace(**config)).to(args.device)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.from_numpy(tr['x']), torch.from_numpy(tr['y'])),
                                                 batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(args.train_seed))
            best = float('inf')
            start = time.time()
            for epoch in range(args.epochs):
                model.train()
                totals = []
                for x, y in loader:
                    x, y = x.to(args.device), y.to(args.device)
                    opt.zero_grad()
                    loss, parts = objective(model, x, y, variant)
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite loss {condition} {variant} epoch {epoch}')
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
                    opt.step()
                    parts['gradient_norm'] = float(norm)
                    totals.append(parts)
                # Isolate validation RNG so validation does not change training randomness.
                rng_cpu, rng_gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all()
                val_score = scores(forecast(model, va['x'], args.samples, args.device, 7000), va['y'])['CRPS']
                torch.set_rng_state(rng_cpu)
                torch.cuda.set_rng_state_all(rng_gpu)
                row = {k: float(np.mean([r[k] for r in totals])) for k in totals[0]}
                row.update(epoch=epoch+1, val_CRPS=val_score, elapsed_seconds=time.time()-start)
                with (run_dir/'epochs.jsonl').open('a') as f:
                    f.write(json.dumps(row)+'\n')
                if val_score < best:
                    best, best_epoch = val_score, epoch+1
                    torch.save(model.state_dict(), run_dir/'best.pt')
                print(f'{condition} {variant} epoch={epoch+1}/{args.epochs} val_CRPS={val_score:.6f} best={best:.6f} seconds={time.time()-start:.1f}', flush=True)
            model.load_state_dict(torch.load(run_dir/'best.pt', map_location=args.device))
            result = scores(forecast(model, te['x'], args.samples, args.device, 8000), te['y'])
            result.update(best_epoch=best_epoch, best_val_CRPS=best,
                          parameters=sum(p.numel() for p in model.parameters()), elapsed_seconds=time.time()-start)
            result['probes'] = probes(model, [tr, te], args.device, 24)
            dump(run_dir/'result.json', result)
            all_results[condition][variant] = result
            dump(out/'results.json', all_results)
            print('DONE', condition, variant, 'CRPS', result['CRPS'], flush=True)
            del model, opt
            torch.cuda.empty_cache()
    all_results['paired_interaction_CRPS'] = ((all_results['S2']['C3_margin_hinge']['CRPS']-all_results['S2']['C0_no_comparison']['CRPS'])
                                              -(all_results['S1']['C3_margin_hinge']['CRPS']-all_results['S1']['C0_no_comparison']['CRPS']))
    dump(out/'results.json', all_results)
    (out/'COMPLETE').write_text('All eight pilot fits and both oracle evaluations finished.\n')
    print('PILOT_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--train', type=int, default=2000)
    parser.add_argument('--val', type=int, default=500)
    parser.add_argument('--test', type=int, default=1000)
    parser.add_argument('--samples', type=int, default=200)
    parser.add_argument('--data-seed', type=int, default=1)
    parser.add_argument('--train-seed', type=int, default=1)
    parser.add_argument('--device', default='cuda')
    run(parser.parse_args())
