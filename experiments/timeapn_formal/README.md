# Formal-protocol ETTh1 validation (2026-12-03)

User requested the new side-chat design, then explicitly excluded rerunning B0.
Run only B1--B4, C1 and C2, seeds 0--4: 30 fits. No old pilot result is a formal
baseline. User supplied `COFE官方结果对比.pdf`, SHA256
`326072dab69122f21dc8779e7835ce3e9606fc2a91ff5c5967c87e187ca1d77f`.
It reports 15 tasks/75 successful fits, population standard deviation (`ddof=0`),
NMAE = official `test_ND`. ETTh1 long historical CRPS 0.3076 +/- 0.0042,
ND 0.3930 +/- 0.0058; author reference CRPS 0.3040 +/- 0.0020,
ND 0.3900 +/- 0.0050. These are rounded historical aggregate references.
No individual historical seeds or exact ETTh1 long logs were located; do not
claim paired differences against them or equality of historical environments.

## Frozen protocol

Use repository `run.py`, official DataManager/Lightning module/Evaluator and
`config/ltsf/etth1/COFE.yaml`. Context 96, horizon 720 follows official launch
script; the PDF does not independently prove historical prediction lengths.
50 epochs, limit_train_batches=100, batch/test_batch 32, workers 8,
Adam lr=.0005, clipping .5, seed 0--4, samples 100, quantiles_num=20
(official evaluator actually evaluates 19 interior levels).
Retain original validation checkpoint selection and original loss weights.
Do not train on empirical CRPS. Do not truncate validation/test or train on a
fixed 2048-window subset. `prepare.py` changes only forecaster class and variant.
Data source: `/212026085405005/COFE/datasets`; hashes saved per worker.

## Exact adaptations and contrasts

- B1: replace inner RevIN with identity; subtract time-domain moving mean and
  restore a history-predicted mean. Channel-shared centered-input MLP.
- B2: add a one-level fixed orthonormal Haar branch; smooth low/high coefficients,
  reconstruct the wavelet mean, fuse time/wavelet means with sigmoid weight.
- B3: add deterministic phase head from historical unit spectrum; circular,
  energy-weighted phase-error supervision. Apply real-FFT rotation to every
  complete output sample and then add the future predicted mean.
- B4: B3 plus log-amplitude MSE and circular phase auxiliary losses on corrected
  output. Spectral loss weight .1; mean/phase supervision weights 1.
- C1: only affine scale push-forward correction; original latent sampling.
- C2: only learned latent transition sampling at inference; original scale decode.

All B variants preserve original latent model, core loss/gating and standard
normal latent sampling; neither C1 nor C2 is mixed into them. Mean window 25,
MLP width 128, Haar depth 1 and auxiliary weights fixed before any test result.
No hyperparameter search is claimed. All branches train jointly, no pretrained
frozen main model. Future factor targets occur only inside training loss.
Dataset-level standardization remains official.

This is an explicitly defined **TimeAPN mechanism adaptation**, not byte-for-byte
official TimeAPN: fixed Haar instead of learned wavelets, channel-shared MLP
instead of its full mean architecture/TCN, real FFT multiplication instead of
the code's absolute-IFFT convolution. Reference inspected:
https://github.com/y563642-max/timeapn/tree/59145a5d38cd3854d72508a4bba6ff75b3c7e26e

FFT implies circular horizon boundaries; DC/Nyquist phase is zero. Unit tests
check zero-rotation identity, real output, integer-shift wraparound, finite
gradients, C1/C2 parameter equality to original, and future-label invariance.
Boundary intervals (first/last 24 steps) should be reported separately from
interior in auxiliary diagnostics. Main official evaluator must remain intact.

## Execution and reporting

`python experiments/timeapn_formal/prepare.py`

`CUDA_VISIBLE_DEVICES=2 python experiments/timeapn_formal/check.py`

Then run official CLI smoke tests for each variant before launching the worker.
Workers keep command files, resolved Lightning configs, all checkpoints,
console logs, exit status and wall times. GPU memory/timing callbacks are retained.
The experiment entry point subclasses the official CLI only to disable duplicate
logger hyperparameter YAML serialization of live model/data objects. Stack traces
showed this consumed minutes at fit/test startup. Checkpoint hyperparameters and
the resolved CLI config remain saved; training, evaluation and selection are inherited.
Never overwrite a run directory. Aggregate completed results with ddof=0 and
show failures; compare new variants pairwise where seed matching is available.
Historical and official comparisons use aggregate means only.

Stage 1 is ETTh1 long; expansion to 15 tasks follows validation selection and
review of stage 1 evidence. ETTh1 has already been explored and is development
evidence rather than untouched confirmatory evaluation.
