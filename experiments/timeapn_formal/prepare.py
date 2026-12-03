"""Freeze the formal protocol before execution; B0 intentionally excluded."""
import hashlib
import json
import subprocess
from pathlib import Path
import yaml

ROOT=Path(__file__).resolve().parents[2]
folder=Path(__file__).resolve().parent
base=yaml.safe_load((ROOT/'config/ltsf/etth1/COFE.yaml').read_text())
for variant in ['B1','B2','B3','B4','C1','C2']:
    cfg=yaml.safe_load(yaml.safe_dump(base))
    cfg['model']['forecaster']['class_path']='experiments.timeapn_formal.model.FormalCOFE'
    cfg['model']['forecaster']['init_args']['variant']=variant
    (folder/f'{variant}.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
print('Prepared six configs; official optimizer/trainer/evaluator settings retained.')
