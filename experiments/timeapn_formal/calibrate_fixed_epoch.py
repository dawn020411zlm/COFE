"""Supplementary fixed-epoch B2 calibration, never fit to test targets.

Use non-overlapping validation targets (indices 0,8,16; stride 96, horizon 720).
Dependent time series: empirical calibration only, no coverage guarantee.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from probts.data.data_manager import DataManager
from probts.model.forecast_module import ProbTSForecastModule
from probts.utils.evaluator import Evaluator

torch.set_num_threads(4)
root=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=False)
dm=DataManager(dataset='etth1',path='/212026085405005/COFE/datasets',context_length=96,
               prediction_length=720,scaler='standard',split_val=True)
selected=[]
for i,batch in enumerate(DataLoader(dm.val_iter_dataset,batch_size=1,num_workers=0)):
    if i%8==0:selected.append(batch)
assert len(selected)==3
vx=torch.cat([b['past_target_cdf'] for b in selected]);vy=torch.cat([b['future_target_cdf'] for b in selected])
evaluator=Evaluator(quantiles_num=20)

def draw(model,x):
    with torch.no_grad():
        b=SimpleNamespace(past_target_cdf=model.scaler.transform(x))
        return model.scaler.inverse_transform(model.forecaster.forecast(b,100)).cpu()

def evaluate(y,samples,past):
    metrics=evaluator(y,samples,past,'h')
    lo,hi=samples.quantile(.05,dim=1),samples.quantile(.95,dim=1)
    width=hi-lo
    score=width+20*(lo-y).clamp_min(0)+20*(y-hi).clamp_min(0)
    return {'CRPS':float(metrics['CRPS']),'ND':float(metrics['ND']),
            'coverage90':float(((y>=lo)&(y<=hi)).float().mean()),
            'width90':float(width.mean()),'interval_score90':float(score.mean())}

records=[]
for seed in range(5):
    job=root/f'B2_s{seed}'
    checkpoints=list(job.rglob('epoch=49-*.ckpt'))
    assert len(checkpoints)==1
    saved=torch.load(checkpoints[0],map_location='cpu',weights_only=False)
    scaler=saved['hyper_parameters']['scaler']
    assert torch.allclose(scaler.mean,dm.scaler.mean)
    assert torch.allclose(scaler.scale,dm.scaler.scale)
    model=ProbTSForecastModule.load_from_checkpoint(str(checkpoints[0]),scaler=scaler).eval()
    torch.manual_seed(10000+seed);vs=draw(model,vx)
    med=vs.quantile(.5,dim=1);lo=vs.quantile(.05,dim=1);hi=vs.quantile(.95,dim=1)
    ratios=torch.where(vy<med,(med-vy)/(med-lo).clamp_min(1e-6),(vy-med)/(hi-med).clamp_min(1e-6))
    factor=float(torch.quantile(ratios.flatten(),.9))
    # Freeze factor and checkpoint before opening any test targets.
    protocol={'seed':seed,'checkpoint':str(checkpoints[0]),'factor':factor,
              'validation_indices':[0,8,16],'target_ranges':[[8640+j*96,8640+j*96+720] for j in [0,8,16]],
              'method':'global quantile ratio, fixed epoch49, no formal coverage guarantee'}
    (out/f'calibration_s{seed}.json').write_text(json.dumps(protocol,indent=2))
    data=np.load(next(job.rglob('predictions.npz')))
    x=torch.tensor(data['past'],dtype=torch.float32);y=torch.tensor(data['future'],dtype=torch.float32)
    torch.manual_seed(20000+seed)
    samples=torch.cat([draw(model,x[i:i+4]) for i in range(0,len(x),4)])
    median=samples.quantile(.5,dim=1,keepdim=True)
    calibrated=median+factor*(samples-median)
    protocol['uncalibrated']=evaluate(y,samples,x)
    protocol['calibrated']=evaluate(y,calibrated,x)
    records.append(protocol)
    (out/f'result_s{seed}.json').write_text(json.dumps(protocol,indent=2))
    print(json.dumps(protocol),flush=True)
(out/'results.json').write_text(json.dumps(records,indent=2))
