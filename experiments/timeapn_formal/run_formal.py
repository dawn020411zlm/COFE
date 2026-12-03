"""Official CLI with runtime-object YAML logging disabled.

Resolved CLI configs and checkpoint hyperparameters are still saved. Only the
logger's duplicate serialization of live model/data objects is suppressed.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run import ProbTSCli, ProbTSDataModule, ProbTSForecastModule


class FormalCLI(ProbTSCli):
    def disable_object_logging(self):
        self.model._log_hyperparams = False
        self.datamodule._log_hyperparams = False

    def set_fit_mode(self):
        super().set_fit_mode()
        self.disable_object_logging()

    def set_test_mode(self):
        super().set_test_mode()
        self.disable_object_logging()


if __name__ == '__main__':
    cli = FormalCLI(datamodule_class=ProbTSDataModule,
                    model_class=ProbTSForecastModule,
                    save_config_kwargs={'overwrite': True}, run=False)
    cli.run()
