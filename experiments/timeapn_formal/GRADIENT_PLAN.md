# Gradient ablations and independent calibration control

D1/D2: B2Full architecture, seeds 0--4, same official ETTh1 96->720 protocol.
D1 (mean_gradient=none): forecast MSE and NLL target y-mhat.detach().
D2 (mean_gradient=mse): forecast MSE target y-mhat; NLL target y-mhat.detach().
Both retain auxiliary mean MSE. All scalar objectives are identical at equal
parameters/input/RNG; only gradients differ. Shared fusion mix still receives
backbone gradients through historical residual inputs in both treatments;
the claim of blocking gradients refers to the predicted-mean target path and
mean-head parameters, not freezing the shared decomposition parameter.

Existing B2/B2Full results remain controls, no B0 training. Smoke tests precede
five-seed queue. No filtering variants by seed0 performance. GPU3 is available;
GPU0/1/2 are occupied by other work. Results: gradient_results.

Calibration: existing validation-selected B2 checkpoints cannot yield an
independent validation calibration test. Instead use fixed epoch49 (50th epoch)
from existing B2 training, with no validation checkpoint selection. Calibrate
a single dimensionless interval expansion factor on validation windows 0,8,16;
their 720-step targets do not overlap at stride768 and precede the test period.
The three windows remain temporally dependent, so claim no finite-sample
coverage guarantee. A pooled empirical 90th percentile chooses the multiplier;
freeze it before reading test targets. Compare calibrated versus uncalibrated
samples from this SAME fixed checkpoint and RNG, not against selected-B2 as
though only calibration changed. This is supplementary exploratory evidence.

Cross-task expansion is gated on all ablation results and calibration review;
freeze the chosen candidate before executing ETTh2 and ETTm2. Do not select a
candidate from one seed. No new stochastic phase or amplitude heads in this stage.
