"""Read-only numerical instrumentation for reproducible failed runs."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from experiments.timeapn_formal.run_formal import FormalCLI
from run import ProbTSDataModule,ProbTSForecastModule

cli=FormalCLI(datamodule_class=ProbTSDataModule,model_class=ProbTSForecastModule,
              save_config_kwargs={'overwrite':True},run=False)
def hook(name):
    def check(module,inputs,output):
        if not isinstance(output,torch.Tensor):return
        finite=torch.isfinite(output)
        maximum=float(output.detach().abs().max())
        if not finite.all() or (name.endswith('fc_logvar') and float(output.detach().max())>88.72):
            details={'module':name,'shape':list(output.shape),'finite':bool(finite.all()),
                     'min':float(output.detach().min()),'max':float(output.detach().max()),
                     'input_max':[float(x.detach().abs().max()) for x in inputs if isinstance(x,torch.Tensor)],
                     'epoch':cli.trainer.current_epoch,'global_step':cli.trainer.global_step}
            print('FIRST_NUMERIC_FAILURE',json.dumps(details),flush=True)
            torch.save({'details':details,'state_dict':cli.model.state_dict(),
                        'inputs':inputs,'output':output.detach()},Path(cli.trainer.default_root_dir)/'numeric_failure.pt')
            raise RuntimeError('Numerical trace stopped at '+name)
    return check
for name,module in cli.model.named_modules():
    if (name.endswith(('fc_logvar','fc_mu')) or name in [
            'forecaster.model.encoder','forecaster.model.auxiliary',
            'forecaster.model.decoder_mu','forecaster.model.decoder_sigma',
            'forecaster.time_mean','forecaster.wave_mean']):
        module.register_forward_hook(hook(name))
cli.run()
