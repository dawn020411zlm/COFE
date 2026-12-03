"""Sequential official CLI jobs on one GPU; preserves all logs and failures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument('--gpu',required=True);p.add_argument('--variants',nargs='+',required=True)
p.add_argument('--out',required=True);a=p.parse_args()
root=Path(__file__).resolve().parents[2];out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
env={**os.environ,'CUDA_VISIBLE_DEVICES':a.gpu,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
data=Path('/212026085405005/COFE/datasets/ETT-small/ETTh1.csv')
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'variants':a.variants,'seeds':[0,1,2,3,4],'context':96,'horizon':720,
          'data_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
          'historical_reference':{'CRPS':[.3076,.0042],'ND':[.3930,.0058],'ddof':0,
             'source':'user supplied COFE官方结果对比.pdf; individual seeds unavailable'},
          'B0':'excluded by explicit user instruction',
          'source_hashes':{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest()
                           for f in [root/'run.py',root/'probts/model/forecast_module.py',
                                     root/'probts/utils/evaluator.py',root/'experiments/timeapn_formal/model.py',
                                     root/'experiments/timeapn_formal/run_formal.py']}}
(out/f'manifest_gpu{a.gpu}.json').write_text(json.dumps(manifest,indent=2))
failures=[]
for seed in range(5):
    for v in a.variants:
        name=f'{v}_s{seed}';job=out/name
        if job.exists():raise RuntimeError(f'Run already exists: {job}')
        job.mkdir()
        cmd=[sys.executable,'experiments/timeapn_formal/run_formal.py','--config',f'experiments/timeapn_formal/{v}.yaml',
             '--seed_everything',str(seed),'--data.data_manager.init_args.path','/212026085405005/COFE/datasets',
             '--data.data_manager.init_args.dataset','etth1',
             '--data.data_manager.init_args.context_length','96',
             '--data.data_manager.init_args.prediction_length','720',
             '--trainer.default_root_dir',str(job),'--trainer.enable_progress_bar','false']
        (job/'command.json').write_text(json.dumps(cmd,indent=2))
        start=time.time();print('START',name,flush=True)
        with (job/'console.log').open('w') as log:
            rc=subprocess.call(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        record={'name':name,'exit_code':rc,'seconds':time.time()-start}
        (job/'status.json').write_text(json.dumps(record,indent=2))
        print('END',json.dumps(record),flush=True)
        if rc:failures.append(name)
(out/f'FINISHED_gpu{a.gpu}.json').write_text(json.dumps({'failures':failures,'complete':not failures},indent=2))
