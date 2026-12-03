"""Start two independent formal workers after all six smoke tests succeed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from report import diagnostics

p = argparse.ArgumentParser()
p.add_argument('--out', required=True, type=Path)
p.add_argument('--smoke', default='smoke_final', type=Path)
a = p.parse_args()
root = Path(__file__).resolve().parents[2]
for variant in ('B1', 'B2', 'B3', 'B4', 'C1', 'C2'):
    directory = root / a.smoke / variant
    for pattern in ('horizons_results.csv', 'predictions.npz', 'config.yaml'):
        files = list(directory.rglob(pattern))
        if len(files) != 1:
            raise RuntimeError(f'{variant}: expected exactly one {pattern}, got {files}')
        if pattern == 'predictions.npz':
            diagnostics(files[0])
out = a.out.resolve()
out.mkdir(parents=True, exist_ok=False)
workers = []
for gpu, variants in [('2', ['B1', 'B2', 'C1']), ('3', ['B3', 'B4', 'C2'])]:
    command = [sys.executable, str(root / 'experiments/timeapn_formal/worker.py'),
               '--gpu', gpu, '--variants', *variants, '--out', str(out)]
    with (out / f'worker_gpu{gpu}.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    workers.append({'gpu': gpu, 'pid': proc.pid, 'variants': variants, 'command': command})
(out / 'workers.json').write_text(json.dumps(workers, indent=2))
print(json.dumps(workers, indent=2))
