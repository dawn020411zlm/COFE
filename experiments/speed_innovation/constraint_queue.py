"""Run three paired training seeds and save aggregate constraint diagnostics."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'runs/constraint_audit_20261127_v1'
OUT.mkdir(parents=True, exist_ok=False)
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES='1', OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2')
(OUT/'manifest.json').write_text(json.dumps(dict(data_seed=1, training_seeds=[0, 1, 2], epochs=20,
    commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()), indent=2))


def execute(seed):
    path = OUT/f'seed_{seed}'
    print(f'START seed={seed}', flush=True)
    with (OUT/f'seed_{seed}.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(HERE/'constraint_pilot.py'), '--out', str(path),
                        '--data-seed', '1', '--train-seed', str(seed)], cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (OUT/f'seed_{seed}_probes.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(HERE/'constraint_probe_checks.py'), str(path)], cwd=ROOT,
                       env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'COMPLETE seed={seed}', flush=True)
    return path


with ThreadPoolExecutor(max_workers=2) as pool:
    paths = list(pool.map(execute, range(3)))
summary = {}
for condition in ['S1', 'S2']:
    summary[condition] = {}
    for variant in ['C0_no_comparison', 'C1_original', 'C2_equation13', 'C3_margin_hinge']:
        records = []
        for path in paths:
            r = json.loads((path/condition/variant/'result.json').read_text())
            e = [json.loads(line) for line in (path/condition/variant/'epochs.jsonl').read_text().splitlines()]
            r.update({k: float(np.mean([a[k] for a in e])) for k in ['comparison_active', 'weighted_comparison_gradient_norm', 'sparsity_gap']})
            records.append(r)
        summary[condition][variant] = {k: dict(mean=float(np.mean([r[k] for r in records])),
                                                  std=float(np.std([r[k] for r in records], ddof=1)))
            for k in ['CRPS', 'MAE', 'coverage90', 'width90', 'comparison_active', 'weighted_comparison_gradient_norm', 'sparsity_gap']}
(OUT/'summary.json').write_text(json.dumps(summary, indent=2))
(OUT/'COMPLETE').write_text('24 model fits and phase-aware/nonlinear probes complete.\n')
print('CONSTRAINT_AUDIT_COMPLETE', flush=True)
