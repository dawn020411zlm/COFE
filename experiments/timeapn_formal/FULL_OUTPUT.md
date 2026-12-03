# B2 full-output loss validation

Control: existing B2 seeds 0--4, no retraining of B0 or B2.
Treatment: B2Full.yaml enables full_output_loss on B2, with identical initial
parameters and inference. The residual target becomes y-mhat(history), without
detach. This applies to both the inherited forecast MSE and Gaussian NLL.
Historical residual reconstruction, KL, sparsity, loss gate and mean auxiliary
MSE remain unchanged. Training is still with the inherited latent prior draws;
inference still uses the original standard normal latent perturbations.

Protocol: ETTh1 96->720, 50 epochs, 100 batches/epoch, batch 32, samples 100,
seeds 0--4. Use validation CRPS for checkpoint selection. No test-set calibration
or hyperparameter selection. Evaluate official CRPS/ND and auxiliary 90%
coverage, width, interval score and boundary behavior. Compare each seed with
existing B2 as well as five-seed aggregates; do not select a winner from seed 0.

check_full_output.py verifies NLL translation equivalence, mean and scale
gradients without mean auxiliary supervision, identical initialization and
inference, finite gradients and no inference dependence on future labels.

Server outputs are isolated in full_output_results. Run aggregation with:
python experiments/timeapn_formal/report.py full_output_results --variants B2Full --intervals

This verifies a correction to the training objective, not a stochastic mean or
phase model. Coverage improvement is an experimental question, not guaranteed.
