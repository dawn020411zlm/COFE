"""Generate gradient-only ablations from the frozen B2Full configuration."""
from pathlib import Path
import yaml
root=Path(__file__).resolve().parent
for name,mode in [('D1','none'),('D2','mse')]:
    config=yaml.safe_load((root/'B2Full.yaml').read_text(encoding='utf-8-sig'))
    config['model']['forecaster']['init_args']['mean_gradient']=mode
    (root/f'{name}.yaml').write_text(yaml.safe_dump(config,sort_keys=False))
