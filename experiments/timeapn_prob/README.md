# TimeAPN-inspired probabilistic reconstruction pilot

This experiment adapts the normalization/reconstruction idea of TimeAPN to COFE.
It is **not a complete reproduction of official TimeAPN** and makes no claim of
new identifiability theory. Original COFE model files are unchanged; audited
variants subclass COFE locally. `mean_reference.py` is a snapshot of the earlier
local mean pilot, retained to make its data utilities and mean predictor reproducible.

## Sources

- COFE experiment base: `958f432f7cb2fcb4c8500c91265fa3f8b3dbb770`.
- TimeAPN: https://github.com/y563642-max/timeapn
- Inspected reference commit: `59145a5d38cd3854d72508a4bba6ff75b3c7e26e`.
- Reference inspected: `models/APN.py` and `exp/exp_main.py`. Official code uses
  an absolute IFFT kernel and grouped convolution in de_normalize; this pilot
  instead defines an explicit real-valued spectral rotation. It does not copy
  the official DWT/TCN architecture or claim numerical equivalence to it.

## Predeclared variants

| Variant | Change relative to preceding relevant control |
|---|---|
| cofe | Original architecture, objective and sampling |
| prior | Inference uses learned latent transition Gaussian, matching forward |
| prior_scale | prior + affine distribution scale push-forward |
| mean_det | prior_scale + local mean removal, deterministic mean reconstruction |
| mean_no_revin | mean_det with inner RevIN replaced by identity |
| mean_prob | mean_det + smooth Gaussian mean uncertainty |
| ap_det | mean_det + deterministic gain and time-displacement correction |
| ap_independent | mean_prob + random gain/displacement, conditioned on history |
| ap_prob | Same factor head additionally conditioned on the shared sampled latent state |

`ap_prob` tests the **latent-transition-distribution route**, not an assertion
that coarse states equal amplitudes and fine states equal phases. A future
coarse/fine semantic mapping would require separate hypotheses and ablations.

Mean uncertainty uses eight interpolated noise knots per channel; log gain uses
a Gaussian distribution; delay uses a Gaussian distribution mapped to circular
phase via `-2*pi*f*delay`. Gain and delay are shared across the forecast window
within a channel. DC/Nyquist are kept real. Circular boundary effects and window-
constant gain/delay are limitations. Residual observation noise is already in
COFE; no extra white observation noise is added. Conditional heads use the same
latent draw as residual decoding; factor noises are conditionally independent.

## Protocol

- ETTh1, seven channels, 96 context / 96 horizon, patch 24.
- Chronological ETT boundaries: train 8640, validation 11520, test 14400.
- Standardization fitted only on training; 2048 uniformly chosen training windows
  with fixed RNG 2810; validation/test stride 24, 117 windows each.
- Seeds 0/1/2, 15 epochs, Adam 0.001, batch 64, clipping 0.5.
- Shared core objective is the existing pilot `M2_full` objective; this is not
  claimed to reproduce all official benchmark hyperparameters.
- Mean models add future-local-mean MSE and original-space ensemble CRPS (8
  training samples) to the residual core objective. Same objective across all
  mean/AP variants; stochastic heads learn through original-space CRPS.
- Checkpoint selected only by validation CRPS with 50 samples; test 100 samples.
  Validation RNG is isolated from training. Finite-ensemble empirical CRPS is
  used consistently; it is not an analytic or unbiased infinite-ensemble CRPS.
- Report CRPS/MAE in train-standardized space, original-unit global NMAE defined
  as sum absolute mean forecast error / sum absolute truth; coverage/width/
  interval score at 50/80/90/95%; energy and all-channel variogram scores.
  This NMAE definition must not be silently compared to another implementation.
- Same-checkpoint factor-noise-off evaluation is diagnostic, not model selection.
- Mean diagnostics use identical residual samples with predicted mean, persistence,
  and oracle future mean. Oracle is explicitly nondeployable, never used in
  checkpoint selection. Future values only enter training targets or diagnostics.
- No test-dependent tuning or adaptive selection of variants within this pilot.

Run `python experiments/timeapn_prob/run.py --check` before training. Each output
directory must be new. Source/data hashes, commit, environment, checkpoints,
epochs, three-seed metrics, and example trajectory ensembles are retained.

This small pilot can reject a particular implementation or motivate larger
experiments; it cannot establish broad performance improvements or novelty.
