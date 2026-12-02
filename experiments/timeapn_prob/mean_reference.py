"""ETTh1 pilot: COFE baseline versus TimeAPN time-domain mean branch only."""
import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'candidate_a'))
from common import COFEVAE, objective, scores, dump


def local_mean(x, window):
    left = window // 2
    right = window - 1 - left
    padded = F.pad(x.transpose(1, 2), (left, right), mode='replicate')
    return F.avg_pool1d(padded, kernel_size=window, stride=1).transpose(1, 2)


class MeanPredictor(nn.Module):
    def __init__(self, context, horizon, channels, hidden=512):
        super().__init__()
        self.context = context
        self.horizon = horizon
        self.channels = channels
        self.net = nn.Sequential(
            nn.Linear(context * channels * 2, hidden), nn.GELU(),
            nn.Linear(hidden, horizon * channels))

    def forward(self, x, mu):
        anchor = mu.mean(dim=1, keepdim=True)
        features = torch.cat((x, mu - anchor), dim=1).flatten(1)
        delta = self.net(features).reshape(-1, self.horizon, self.channels)
        return delta + anchor


def load_splits(csv_path, context, horizon):
    frame = pd.read_csv(csv_path)
    values = frame.drop(columns=['date']).to_numpy(dtype=np.float32)
    n = len(values)
    train_end = 12 * 30 * 24
    val_end = 16 * 30 * 24
    test_end = 20 * 30 * 24
    if n < test_end:
        raise ValueError(f'ETTh1 has {n} rows; expected at least {test_end}')
    mean = values[:train_end].mean(axis=0, keepdims=True)
    std = values[:train_end].std(axis=0, keepdims=True)
    values = ((values - mean) / np.maximum(std, 1e-6)).astype('float32')
    starts = {
        'train': np.arange(0, train_end - context - horizon + 1),
        'val': np.arange(train_end - context, val_end - context - horizon + 1, 24),
        'test': np.arange(val_end - context, test_end - context - horizon + 1, 24),
    }
    return values, starts, {'rows': n, 'channels': values.shape[1],
                            'train_end': train_end, 'val_end': val_end,
                            'test_end': test_end, 'train_mean': mean.ravel().tolist(),
                            'train_std': std.ravel().tolist()}


def windows(values, starts, context, horizon):
    x = np.stack([values[s:s + context] for s in starts])
    y = np.stack([values[s + context:s + context + horizon] for s in starts])
    return x.astype('float32'), y.astype('float32')


def sample_forecast(model, x, count, device, seed, batch=32):
    torch.manual_seed(seed)
    model.eval()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(x), batch):
            xb = torch.from_numpy(x[start:start + batch]).to(device)
            chunks.append(model.sample(xb, count).cpu().numpy())
    return np.concatenate(chunks, axis=1)


def build_model(config, seed):
    torch.manual_seed(seed)
    return COFEVAE(SimpleNamespace(**config))


def run(args):
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    csv_path = Path(args.csv)
    context, horizon = args.context, args.horizon
    values, split_starts, data_audit = load_splits(csv_path, context, horizon)
    split_data = {key: windows(values, starts, context, horizon)
                  for key, starts in split_starts.items()}
    config = dict(seq_len=context, pred_len=horizon, patch_len=args.patch,
                  multistep=True, dynamic_dim=128, hidden_layers=2,
                  hidden_dim=256, n_vars=values.shape[1], d_model=128,
                  d_ff=256, e_layers=1, dropout=.1, activation='relu',
                  n_heads=8, factor=3, sample_schedule=10)
    source = ROOT / 'probts/model/nn/prob/COFE.py'
    dump(out / 'manifest.json', {
        'protocol': 'ETTh1 multivariate; COFE split boundaries; train-only standardization',
        'args': vars(args), 'data_audit': data_audit, 'model': config,
        'data_sha256': hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        'cofe_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'],
                                              cwd=ROOT, text=True).strip(),
        'mean_method': 'TimeAPN time-domain centered sliding mean with replicate padding; '
                       'mean-only MLP predicts future local mean; no DWT, phase or amplitude branch.'})

    train_x, train_y = split_data['train']
    if len(train_x) > args.train_windows:
        rng = np.random.default_rng(2810)
        selected = np.sort(rng.choice(len(train_x), args.train_windows, replace=False))
        train_x, train_y = train_x[selected], train_y[selected]
    val_x, val_y = split_data['val']
    test_x, test_y = split_data['test']

    results = []
    for seed in args.seeds:
        for variant in ('cofe', 'cofe_timeapn_mean'):
            name = f'{variant}_s{seed}'
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            model = build_model(config, seed).to(args.device)
            mean_model = (MeanPredictor(context, horizon, values.shape[1]).to(args.device)
                          if variant == 'cofe_timeapn_mean' else None)
            parameters = list(model.parameters()) + (
                list(mean_model.parameters()) if mean_model is not None else [])
            optimizer = torch.optim.Adam(parameters, lr=args.lr)
            best = float('inf')
            best_epoch = 0
            best_path = out / f'{name}.pt'
            start_time = time.time()
            for epoch in range(args.epochs):
                model.train()
                if mean_model is not None:
                    mean_model.train()
                order = np.random.default_rng(seed * 1000 + epoch).permutation(len(train_x))
                epoch_losses = []
                for begin in range(0, len(order), args.batch):
                    indices = order[begin:begin + args.batch]
                    xb0 = torch.from_numpy(train_x[indices]).to(args.device)
                    yb0 = torch.from_numpy(train_y[indices]).to(args.device)
                    optimizer.zero_grad(set_to_none=True)
                    if mean_model is None:
                        xb, yb = xb0, yb0
                        forecast_loss, parts = objective(model, xb, yb, 'M2_full')
                        loss = forecast_loss
                        mean_loss_value = 0.0
                    else:
                        mux = local_mean(xb0, args.mean_window)
                        muy = local_mean(torch.cat((xb0, yb0), dim=1),
                                         args.mean_window)[:, context:]
                        xb, yb = xb0 - mux, yb0 - muy
                        mean_hat = mean_model(xb0, mux)
                        mean_loss = F.mse_loss(mean_hat, muy)
                        forecast_loss, parts = objective(model, xb, yb, 'M2_full')
                        loss = forecast_loss + args.mean_loss_weight * mean_loss
                        mean_loss_value = float(mean_loss.detach())
                    if not torch.isfinite(loss):
                        raise RuntimeError(f'Nonfinite loss in {name}, epoch {epoch + 1}')
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters, .5,
                                                   error_if_nonfinite=True)
                    optimizer.step()
                    epoch_losses.append((float(loss.detach()), mean_loss_value))

                model.eval()
                if mean_model is not None:
                    mean_model.eval()
                val_predictions = []
                torch.manual_seed(700000 + seed)
                with torch.no_grad():
                    for begin in range(0, len(val_x), 32):
                        xb0 = torch.from_numpy(val_x[begin:begin + 32]).to(args.device)
                        if mean_model is None:
                            draws = model.sample(xb0, args.val_samples)
                        else:
                            mux = local_mean(xb0, args.mean_window)
                            residual_draws = model.sample(xb0 - mux, args.val_samples)
                            draws = residual_draws + mean_model(xb0, mux).unsqueeze(0)
                        val_predictions.append(draws.cpu().numpy())
                val_draws = np.concatenate(val_predictions, axis=1)
                val_crps = scores(val_draws, val_y)['CRPS']
                mean_train_loss = float(np.mean([row[1] for row in epoch_losses]))
                print(name, 'epoch', epoch + 1,
                      'val_CRPS', round(val_crps, 6),
                      'mean_MSE', round(mean_train_loss, 6), flush=True)
                if val_crps < best:
                    best, best_epoch = val_crps, epoch + 1
                    state = {'model': model.state_dict(),
                             'mean_model': mean_model.state_dict() if mean_model is not None else None}
                    torch.save(state, best_path)

            state = torch.load(best_path, map_location=args.device, weights_only=True)
            model.load_state_dict(state['model'])
            if mean_model is not None:
                mean_model.load_state_dict(state['mean_model'])
                mux = np.concatenate([local_mean(torch.from_numpy(test_x[i:i + 32]).to(args.device),
                                                 args.mean_window).cpu().numpy()
                                      for i in range(0, len(test_x), 32)])
                residual_x = test_x - mux
                residual_draws = sample_forecast(model, residual_x, args.samples,
                                                 args.device, 800000 + seed)
                with torch.no_grad():
                    mean_hat = np.concatenate([
                        mean_model(torch.from_numpy(test_x[i:i + 32]).to(args.device),
                                   torch.from_numpy(mux[i:i + 32]).to(args.device)).cpu().numpy()
                        for i in range(0, len(test_x), 32)])
                test_draws = residual_draws + mean_hat[None, ...]
            else:
                test_draws = sample_forecast(model, test_x, args.samples,
                                             args.device, 800000 + seed)
            result = {'name': name, 'seed': seed, 'variant': variant,
                      'best_epoch': best_epoch, 'best_val_CRPS': best,
                      'metrics': scores(test_draws, test_y),
                      'n_train_windows': len(train_x), 'n_val_windows': len(val_x),
                      'n_test_windows': len(test_x), 'seconds': time.time() - start_time}
            dump(out / f'{name}.json', result)
            results.append(result)
            print('RESULT', name, json.dumps(result['metrics']), flush=True)
            del model, mean_model, optimizer, test_draws
            torch.cuda.empty_cache()
    dump(out / 'summary.json', results)
    dump(out / 'DONE.json', {'complete': True, 'fits': len(results)})


def check(args):
    torch.set_num_threads(2)
    x = torch.randn(8, args.context, 7)
    y = torch.randn(8, args.horizon, 7)
    mean_x = local_mean(x, args.mean_window)
    mean_y = local_mean(torch.cat((x, y), dim=1), args.mean_window)[:, args.context:]
    predictor = MeanPredictor(args.context, args.horizon, 7)
    estimate = predictor(x, mean_x)
    assert mean_x.shape == x.shape and mean_y.shape == y.shape
    assert estimate.shape == y.shape and torch.isfinite(estimate).all()
    assert torch.isfinite((x - mean_x)).all()
    (estimate.square().mean() + (y - mean_y).square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in predictor.parameters())
    print('MEAN_CHECKS_PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--csv', default='datasets/ETT-small/ETTh1.csv')
    parser.add_argument('--out', default='runs/timeapn_mean_etth1')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--context', type=int, default=96)
    parser.add_argument('--horizon', type=int, default=96)
    parser.add_argument('--patch', type=int, default=24)
    parser.add_argument('--mean-window', type=int, default=25)
    parser.add_argument('--mean-loss-weight', type=float, default=1.0)
    parser.add_argument('--train-windows', type=int, default=2048)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--lr', type=float, default=.001)
    parser.add_argument('--samples', type=int, default=100)
    parser.add_argument('--val-samples', type=int, default=50)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    check(args) if args.check else run(args)
