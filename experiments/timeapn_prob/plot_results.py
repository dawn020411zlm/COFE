"""Static diagnostic figures; fixed example chosen before inspecting forecasts."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p=argparse.ArgumentParser();p.add_argument('--report',required=True);p.add_argument('--runs',nargs='+',required=True)
args=p.parse_args();out=Path(args.report)
a=json.loads((out/'aggregate.json').read_text())
names=list(a)
fig,axes=plt.subplots(1,2,figsize=(13,5.5))
x=np.arange(len(names))
axes[0].bar(x,[a[v]['CRPS']['mean'] for v in names],yerr=[a[v]['CRPS']['std'] for v in names],capsize=3,color='#297b9a')
axes[0].set_ylabel('CRPS (lower is better)');axes[0].set_title('Mean and seed standard deviation')
axes[1].errorbar(x,[a[v]['coverage90']['mean'] for v in names],yerr=[a[v]['coverage90']['std'] for v in names],fmt='o',capsize=3,color='#d58335')
axes[1].axhline(.9,color='black',linestyle='--',label='Nominal 90%')
axes[1].set_ylabel('Empirical coverage');axes[1].set_title('90% prediction interval coverage');axes[1].legend()
for ax in axes:
    ax.set_xticks(x,names,rotation=55,ha='right');ax.grid(axis='y',alpha=.2)
fig.suptitle('ETTh1 96 -> 96 | paired 3-seed pilot | 2048 training windows')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
fig,axes=plt.subplots(2,1,figsize=(12,7),sharex=True,sharey=True)
for ax,v in zip(axes,['cofe','ap_prob']):
    paths=[Path(r)/f'{v}_s0_examples.npz' for r in args.runs]
    path=next(path for path in paths if path.exists())
    d=np.load(path);s=d['samples'][:,0,:,-1];y=d['target'][0,:,-1]
    lo,hi=np.quantile(s,[.05,.95],axis=0)
    ax.fill_between(np.arange(len(y)),lo,hi,alpha=.25,color='#297b9a',label='90% interval')
    ax.plot(s.mean(0),color='#297b9a',label='Forecast mean')
    ax.plot(y,color='#c24638',label='Observed future');ax.set_title(v);ax.set_ylabel('Standardized OT')
    ax.legend(loc='upper right');ax.grid(alpha=.2)
axes[-1].set_xlabel('Forecast step')
fig.suptitle('Fixed illustration: seed 0, first test window, OT channel (not selected for quality)')
fig.tight_layout();fig.savefig(out/'forecast_examples.png',dpi=160);plt.close(fig)
print('Saved comparison.png and forecast_examples.png')
