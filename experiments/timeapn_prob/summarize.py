"""Aggregate every predeclared fit, without choosing models using test scores."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

VARIANTS=['cofe','prior','prior_scale','mean_det','mean_no_revin','mean_prob','ap_det','ap_independent','ap_prob']
METRICS=['CRPS','MAE','NMAE_original_global','coverage90','width90','interval_score90','energy_score','variogram_p05']


def main(args):
    records=[]
    for directory in args.inputs:
        path=Path(directory)
        if not (path/'DONE.json').exists():raise RuntimeError(f'Incomplete run: {path}')
        records.extend(json.loads((path/'summary.json').read_text()))
    keys=[(r['variant'],r['seed']) for r in records]
    assert len(keys)==len(set(keys))==27, 'Expected exactly 27 distinct completed fits'
    assert set(keys)=={(v,s) for v in VARIANTS for s in [0,1,2]}
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    aggregate={}
    for variant in VARIANTS:
        rows=sorted([r for r in records if r['variant']==variant],key=lambda r:r['seed'])
        aggregate[variant]={m:dict(mean=float(np.mean([r['metrics'][m] for r in rows])),
                                   std=float(np.std([r['metrics'][m] for r in rows],ddof=1)))
                            for m in METRICS}
        base=sorted([r for r in records if r['variant']=='cofe'],key=lambda r:r['seed'])
        aggregate[variant]['paired_CRPS_difference_vs_cofe']=[r['metrics']['CRPS']-b['metrics']['CRPS'] for r,b in zip(rows,base)]
    (out/'all_results.json').write_text(json.dumps(records,indent=2,allow_nan=False))
    (out/'aggregate.json').write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    with (out/'metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['variant',*[f'{m}_{s}' for m in METRICS for s in ['mean','std']]])
        for v in VARIANTS:writer.writerow([v,*[aggregate[v][m][s] for m in METRICS for s in ['mean','std']]])
    lines=['# ETTh1 paired pilot results','',
           'All 27 fits completed. Mean +/- sample standard deviation over three seeds.',
           'These are small-budget pilot results, not a full benchmark or statistical significance claim.','',
           '| Variant | CRPS | MAE | 90% coverage | 90% width | 90% interval score | Energy score |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for v in VARIANTS:
        a=aggregate[v]
        lines.append('| '+v+' | '+ ' | '.join(f"{a[m]['mean']:.5f} +/- {a[m]['std']:.5f}" for m in METRICS if m in ['CRPS','MAE','coverage90','width90','interval_score90','energy_score'])+' |')
    lines+=['','## Paired test CRPS differences (variant minus original COFE)','',
            'Negative means lower CRPS; no test-based retraining or hyperparameter selection was performed.','']
    for v in VARIANTS:lines.append(f"- {v}: {aggregate[v]['paired_CRPS_difference_vs_cofe']}")
    lines+=['','## Mean reconstruction diagnostics','',
            'Oracle uses true future means and is NOT a deployable model result. Values below are averages across seeds.','',
            '| Variant | Mean MSE | Persistence MSE | Predicted mean CRPS | Persistence CRPS | Oracle CRPS |',
            '|---|---:|---:|---:|---:|---:|']
    for v in VARIANTS:
        rows=[r['mean_diagnostics'] for r in records if r['variant']==v and 'mean_diagnostics' in r]
        if not rows:continue
        vals=[np.mean([r[k] for r in rows]) for k in ['predicted_mean_MSE','last_value_mean_MSE']]
        vals += [np.mean([r[k]['CRPS'] for r in rows]) for k in ['same_residual_predicted','same_residual_last','ORACLE_future_mean_not_deployable']]
        lines.append('| '+v+' | '+' | '.join(f'{val:.5f}' for val in vals)+' |')
    lines+=['','## Same-checkpoint factor-noise-off diagnostic','',
            '| Variant | Stochastic CRPS | Noise-off CRPS | Stochastic coverage90 | Noise-off coverage90 |',
            '|---|---:|---:|---:|---:|']
    for v in VARIANTS:
        rows=[r for r in records if r['variant']==v and 'same_checkpoint_factor_noise_off' in r]
        if not rows:continue
        vals=[np.mean([r[k][m] for r in rows]) for m in ['CRPS','coverage90'] for k in ['metrics','same_checkpoint_factor_noise_off']]
        lines.append('| '+v+' | '+' | '.join(f'{val:.5f}' for val in vals)+' |')
    (out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[:16]))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inputs',nargs='+',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
