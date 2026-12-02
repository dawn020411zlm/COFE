# Candidate A controlled validation

This is a synthetic diagnostic of phase conditioning, not a real-data benchmark
or proof of identifiability. Upstream COFE source, objective, sampling, and
regularization-view indexing are preserved. Base commit: a53409a.

Four variants: unchanged COFE; widened observation encoder; a 32-feature
spectral magnitude conditioner; a parameter-identical phase conditioner.
Conditioning is added at one site, the observation encoder output. Phase uses
sin/cos pairs and cross-half phase differences, weighted down at low amplitude.
Both conditioners use only the 128 observed values. The two known generator
frequency bands (periods 64 and 8) are fixed for this diagnostic; they are not
claimed to be automatically selected or suitable for arbitrary real data.

The original two 2D rotation processes use periods 64/8, damping .98, sparse
innovation probability .05 for slow and 1 for fast, with variance-normalized
innovations. Independent train/validation/test trajectories and paired random
numbers are used. A fixed orthogonal observation mixing matrix is shared.
Scenes: no drift; low/high deterministic phase drift (.025/.075 rad per step
maximum initial drift, signed independently per block, with mild acceleration);
amplitude drift; observational noise increased from .02 to .20. These are
in-distribution experiments: each model is trained and tested in its own scene.
The latent process and innovation realizations are identical across scenes.
There is no per-channel zero-phase alignment or future-phase supervision.

Default: three independent data/training seeds, 1024/256/512 trajectories,
128 history, 24 forecast, 20 epochs, batch 64, Adam .001, gradient clipping .5.
Checkpoint selection uses only validation CRPS (50 samples); test uses 200
samples for all variants. Report CRPS, coverage, interval width and score,
energy score and whole-block OLS recovery. Equal epochs/data/optimizer updates;
runtime and parameter counts are reported rather than claimed identical FLOPs.

Probe targets include underlying unwarped factors and transformed observed
factors. Train-only OLS fitting evaluates held-out R2 using all four dimensions
of each regularization view, allowing within-block linear transformations.
Because upstream slices the FIRST 24 history positions, probes use those exact
targets. These probes are linear diagnostics, not proof of nonlinear block
identifiability. Both the designated and best swapped assignment are reported;
the full cross-recovery matrix must be considered when interpreting leakage.

Upstream comparison loss max(.2, sparsity_s-sparsity_f) and inference noise
differences from training remain unchanged. No fixes are silently combined with
phase conditioning. Loss activation and numerical diagnostics are logged.

Success requires reproducible phase-scene CRPS and calibration improvement,
with maintained/improved recovery, beyond both capacity and magnitude controls.
An improvement against original alone does not establish phase specificity.
Small seeds and synthetic data bound any conclusion; negative findings count.

Run from repository root with the existing COFE environment:

```bash
python experiments/candidate_a/run.py --check
CUDA_VISIBLE_DEVICES=2 python -u experiments/candidate_a/run.py --out runs/candidate_a
```

Results JSON, logs and checkpoints are saved per fit; completed JSON fits are
skipped on resume. Use a new output directory after any code/protocol change.
Do not publish checkpoints or generated data in Git.
