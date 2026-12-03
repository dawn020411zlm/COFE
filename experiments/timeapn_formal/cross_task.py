"""Frozen ETTh2/ETTm2 B2 versus B2Full validation, no baseline training."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

root=Path(__file__).resolve().parents[2]
p=argparse.ArgumentParser()
p.add_argument('mode',choices=['prepare','smoke','run','launch'])
p.add_argument('--gpu',default='3')
p.add_argument('--out',default='cross_task_results')
a=p.parse_args()
configs=root/'experiments/timeapn_formal/cross_configs'
configs.mkdir(exist_ok=True)
for dataset in ['etth2','ettm2']:
    for variant in ['B2','B2Full']:
        cfg=yaml.safe_load((root/f'config/ltsf/{dataset}/COFE.yaml').read_text())
        cfg['model']['forecaster']['class_path']='experiments.timeapn_formal.model.FormalCOFE'
        cfg['model']['forecaster']['init_args'].update(variant='B2',full_output_loss=variant=='B2Full')
        (configs/f'{dataset}_{variant}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
if a.mode=='prepare':sys.exit(0)
out=(root/a.out).resolve()
if a.mode=='launch':
    for dataset in ['etth2','ettm2']:
        for variant in ['B2','B2Full']:
            job=root/'cross_task_smoke'/f'{dataset}_{variant}_s0'
            status=json.loads((job/'status.json').read_text())
            assert status['exit_code']==0
            assert len(list(job.rglob('predictions.npz')))==1
    out.mkdir(exist_ok=False)
    with (out/'worker.log').open('w') as log:
        proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'run',
                               '--gpu',a.gpu,'--out',str(out)],cwd=root,
                              stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    (out/'launcher.json').write_text(json.dumps({'pid':proc.pid,'gpu':a.gpu}))
    print('STARTED',proc.pid,flush=True)
    sys.exit(0)
if a.mode=='smoke':out=root/'cross_task_smoke'
out.mkdir(exist_ok=True)
files=[root/'experiments/timeapn_formal/model.py',root/'experiments/timeapn_formal/run_formal.py',Path(__file__),*configs.glob('*.yaml')]
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'mode':a.mode,'datasets':['etth2','ettm2'],'variants':['B2','B2Full'],'seeds':list(range(5)),
          'context':96,'horizon':720,'B0':'not rerun','references':'Do not use ETTh1 historical values for these tasks.',
          'sha256':{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
          'data_sha256':{name:hashlib.sha256(Path('/212026085405005/COFE/datasets/ETT-small',name).read_bytes()).hexdigest() for name in ['ETTh2.csv','ETTm2.csv']}}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
env={**os.environ,'CUDA_VISIBLE_DEVICES':a.gpu,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
failures=[]
for seed in ([0] if a.mode=='smoke' else range(5)):
    for dataset in ['etth2','ettm2']:
        for variant in ['B2','B2Full']:
            name=f'{dataset}_{variant}_s{seed}';job=out/name;job.mkdir(exist_ok=False)
            cmd=[sys.executable,'experiments/timeapn_formal/run_formal.py','--config',str(configs/f'{dataset}_{variant}.yaml'),
                 '--seed_everything',str(seed),'--data.data_manager.init_args.path','/212026085405005/COFE/datasets',
                 '--data.data_manager.init_args.dataset',dataset,'--data.data_manager.init_args.context_length','96',
                 '--data.data_manager.init_args.prediction_length','720','--trainer.default_root_dir',str(job),
                 '--trainer.enable_progress_bar','false']
            if a.mode=='smoke':cmd+=['--data.batch_size','2','--data.test_batch_size','2','--trainer.max_epochs','1',
                                    '--trainer.limit_train_batches','1','--trainer.limit_val_batches','1',
                                    '--trainer.limit_test_batches','1','--trainer.limit_predict_batches','1']
            (job/'command.json').write_text(json.dumps(cmd,indent=2))
            start=time.time();print('START',name,flush=True)
            with (job/'console.log').open('w') as log:
                rc=subprocess.call(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            result={'name':name,'exit_code':rc,'seconds':time.time()-start}
            (job/'status.json').write_text(json.dumps(result,indent=2));print('END',result,flush=True)
            if rc:
                failures.append(name)
                if a.mode=='smoke':sys.exit(rc)
(out/'FINISHED.json').write_text(json.dumps({'complete':not failures,'failures':failures},indent=2))
