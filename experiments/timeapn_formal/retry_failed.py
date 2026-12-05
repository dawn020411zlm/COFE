"""Retry recorded failures in isolated folders; never overwrite first attempts."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--gpu',default='3')
p.add_argument('--config-dir');p.add_argument('--all-ettm2',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[2];out=(root/a.out).resolve();out.mkdir(exist_ok=False)
names=json.loads((root/'cross_task_results/FINISHED.json').read_text())['failures']
if a.all_ettm2:names=[f'ettm2_{v}_s{s}' for s in range(5) for v in ['B2','B2Full']]
env={**os.environ,'CUDA_VISIBLE_DEVICES':a.gpu,'OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4','PYTHONUNBUFFERED':'1'}
manifest={'commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),
          'names':names,'config_dir':a.config_dir,'note':'Original failures retained. Changed configurations are separate sensitivity experiments.'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
failed=[]
for name in names:
    source=root/'cross_task_results'/name
    cmd=json.loads((source/'command.json').read_text())
    job=out/name;job.mkdir()
    cmd[cmd.index('--trainer.default_root_dir')+1]=str(job)
    if a.config_dir:
        dataset,variant,_=name.split('_')
        cmd[cmd.index('--config')+1]=str(root/a.config_dir/f'{dataset}_{variant}.yaml')
    (job/'command.json').write_text(json.dumps(cmd,indent=2))
    print('START',name,flush=True);start=time.time()
    with (job/'console.log').open('w') as log:
        rc=subprocess.call(cmd,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    record={'name':name,'exit_code':rc,'seconds':time.time()-start}
    (job/'status.json').write_text(json.dumps(record,indent=2));print('END',record,flush=True)
    if rc:failed.append(name)
(out/'FINISHED.json').write_text(json.dumps({'complete':not failed,'failures':failed},indent=2))
