"""Launch the predeclared pilot on two explicitly chosen GPUs (server only)."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[2]
runs = root / 'runs'
runs.mkdir(exist_ok=True)
jobs = [(2, 'interfaces_v1', ['cofe', 'prior', 'prior_scale', 'mean_det', 'mean_no_revin', 'mean_prob']),
        (3, 'amplitude_phase_v1', ['ap_det', 'ap_independent', 'ap_prob'])]
if any((runs/name).exists() or (runs/(name+'.log')).exists() for _,name,_ in jobs):
    raise RuntimeError('Existing run/log: refusing a duplicate launch')
records = []
for gpu, name, variants in jobs:
    cmd = [sys.executable, '-u', 'experiments/timeapn_prob/run.py', '--out', 'runs/'+name,
           '--variants', *variants]
    with (runs/(name+'.log')).open('w') as log:
        proc = subprocess.Popen(cmd, cwd=root, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    records.append(dict(gpu=gpu, pid=proc.pid, name=name, command=cmd))
(runs/'launch.json').write_text(json.dumps(records, indent=2))
print(json.dumps(records, indent=2))
