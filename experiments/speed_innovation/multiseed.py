"""Resumable paired 5-data-seed x 3-training-seed replication of the pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def compatible(path, d, s):
    if not (path/'COMPLETE').exists():
        return False
    manifest = json.loads((path/'manifest.json').read_text())
    expected = dict(data_seed=d, train_seed=s, epochs=20, train=2000, val=500, test=1000, samples=200)
    return (all(manifest['args'].get(k) == v for k, v in expected.items())
            and manifest['runner_sha256'] == hashlib.sha256((HERE/'pilot.py').read_bytes()).hexdigest()
            and manifest['source_sha256'] == hashlib.sha256((ROOT/'probts/model/nn/prob/COFE.py').read_bytes()).hexdigest())


def summarize(root, statuses):
    rows = []
    variants = ['M1_no_constraints', 'M2_full', 'M3_no_sparse', 'M4_no_comparison']
    for item in statuses:
        if item['state'] != 'complete':
            continue
        result = json.loads((Path(item['path'])/'results.json').read_text())
        for c in ['S1', 'S2']:
            for v in variants:
                row = dict(data_seed=item['data_seed'], train_seed=item['train_seed'], condition=c, variant=v)
                row.update({k: result[c][v][k] for k in ['CRPS', 'MAE', 'coverage90', 'width90']})
                epochs = [json.loads(line) for line in (Path(item['path'])/c/v/'epochs.jsonl').read_text().splitlines()]
                row['comparison_active_fraction'] = float(np.mean([e['comparison_active'] for e in epochs]))
                rows.append(row)
    if rows:
        with (root/'per_seed.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if len(statuses) != 15 or any(s['state'] != 'complete' for s in statuses):
        return
    summary = {}
    for c in ['S1', 'S2']:
        summary[c] = {}
        for v in variants:
            subset = [r for r in rows if r['condition'] == c and r['variant'] == v]
            summary[c][v] = {k: dict(mean=float(np.mean([r[k] for r in subset])),
                                    std_across_15_runs=float(np.std([r[k] for r in subset], ddof=1)))
                             for k in ['CRPS', 'MAE', 'coverage90', 'width90', 'comparison_active_fraction']}
    interactions = []
    for d in range(5):
        by_training_seed = []
        for s in range(3):
            subset = {(r['condition'], r['variant']): r['CRPS'] for r in rows if r['data_seed'] == d and r['train_seed'] == s}
            by_training_seed.append((subset['S2', 'M2_full']-subset['S2', 'M1_no_constraints'])
                                    -(subset['S1', 'M2_full']-subset['S1', 'M1_no_constraints']))
        interactions.append(float(np.mean(by_training_seed)))
    # Data seeds are the independent units; training seeds are averaged within each.
    rng = np.random.default_rng(42)
    bootstrap = np.mean(rng.choice(interactions, size=(10000, 5), replace=True), axis=1)
    summary['paired_interaction'] = dict(by_data_seed=interactions, mean=float(np.mean(interactions)),
                                        exploratory_cluster_bootstrap_95=np.quantile(bootstrap, [.025, .975]).tolist(),
                                        note='Only five independent data seeds; interval is exploratory.')
    write_json(root/'summary.json', summary)
    (root/'COMPLETE').write_text('All 15 seed combinations completed and aggregated.\n')


def main(args):
    root = Path(args.out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    settings = dict(data_seeds=list(range(5)), training_seeds=list(range(3)), epochs=20,
                    train=2000, val=500, test=1000, samples=200, workers=args.workers, gpu=args.gpu,
                    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())
    if (root/'queue_manifest.json').exists():
        if json.loads((root/'queue_manifest.json').read_text()) != settings:
            raise RuntimeError('Existing queue settings differ; choose a new output directory.')
    else:
        write_json(root/'queue_manifest.json', settings)
    statuses = []
    def execute(d, s):
        destination = root/f'data_{d}_train_{s}'
        item = dict(data_seed=d, train_seed=s, path=str(destination), state='running')
        prior = Path(args.reuse).resolve() if args.reuse else destination
        if compatible(prior, d, s):
            item.update(path=str(prior), state='complete', reused=True)
            return item
        if compatible(destination, d, s):
            item.update(state='complete', reused=True)
            return item
        if destination.exists():
            item.update(state='failed', reason='Incomplete existing run retained; use a fresh queue directory to retry.')
            return item
        command = [sys.executable, '-u', str(HERE/'pilot.py'), '--out', str(destination),
                   '--data-seed', str(d), '--train-seed', str(s)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
        print(f'START data={d} training={s}', flush=True)
        with (root/f'data_{d}_train_{s}.log').open('w') as log:
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        item.update(state='complete' if code == 0 and compatible(destination, d, s) else 'failed', exit_code=code)
        return item
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(execute, d, s) for d in range(5) for s in range(3)]
        for future in as_completed(futures):
            statuses.append(future.result())
            write_json(root/'status.json', statuses)
            summarize(root, statuses)
            print(json.dumps(statuses[-1]), flush=True)
    if not (root/'COMPLETE').exists():
        raise RuntimeError('Some runs failed; consult status.json and individual logs.')
    print('MULTISEED_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--reuse')
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--workers', type=int, default=2)
    main(parser.parse_args())
