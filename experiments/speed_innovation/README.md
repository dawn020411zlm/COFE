# Speed versus innovation sparsity: first-stage pilot

This experiment imports the unchanged upstream COFE implementation. It tests a
synthetic-data hypothesis, not a reproduction of the paper's benchmark scores.

## Protocol

- Independent 4D trajectories: two 2D damped rotation processes, rho=0.98,
  periods 64 and 8, burn-in 1000. Each trajectory supplies one context/future pair.
- S1: slow/sparse and fast/dense. S2: slow/dense and fast/sparse.
- Sparse event probability 0.05; dense probability 1. Background noise scale 0.01.
  Noise is normalized so each stationary coordinate has variance 1 in expectation.
- The same orthogonal mixing matrix and paired random numbers are used across
  conditions. Train/validation/test use independent RNG seeds.
- Context 128, horizon 24; 2000/500/1000 trajectories; 20 epochs; Adam 0.001;
  batch 128; gradient clipping 0.5; 200 predictive samples; best validation CRPS.
- Data seed 1 and training seed 1. This pilot cannot establish significance.
- All variants share initialization, batch order, architecture and validation RNG.
  Ground-truth factors/events never enter model training or checkpoint selection.

## Architecture mapping and deviations from the conceptual proposal

The upstream model does NOT implement two independent 2D latent encoders.
It encodes patches into a 128D state and maps the shared state to two 4D
regularization views through `transition`. The same `estimatenoise` module is
applied to both. We retain this architecture and upstream ETTh1 model sizes and
loss weights; only context/horizon/observed dimension and training data change.

For context 128 > horizon 24, upstream `encode` concatenates reconstruction and
forecast representations, then slices the FIRST 24 positions. Thus these two
regularization views refer to the first 24 HISTORY positions. Probes must align
with those history positions, not the forecast or the last 24 context positions.
This behavior is preserved, not silently repaired.

Upstream comparison loss is `max(0.2, sparsity_s - sparsity_f)`. Its derivative
is zero whenever the difference is below 0.2; when active, minimizing it reduces
that difference. This is not a conventional minimum-margin ranking hinge. The
pilot preserves this exact objective and records its activation fraction.
The upstream sparsity sigmoid hardcodes threshold 1e-5; it does not use the
configuration's `zero_threshold`. That behavior is also retained.

| Variant | Sparse weight | Comparison weight |
|---|---:|---:|
| M1_no_constraints | 0 | 0 |
| M2_full | 0.01 | 0.1 |
| M3_no_sparse | 0 | 0.1 |
| M4_no_comparison | 0.01 | 0 |

All variants keep KL weight 0.01, reconstruction/forecast MSE, Gaussian NLL with
the upstream threshold gate, RevIN, and upstream inference sampling. M1 is an
ablation of COFE, not a newly designed two-encoder VAE. M2 is the original
architecture/objective under a synthetic-data training adapter.

## Outputs and interpretation

`manifest.json` records settings, versions, source hashes and Git revision.
`S*_data_audit.json` records variance, event frequencies and split hashes.
Each fit saves an epoch JSONL log, best checkpoint and result JSON. Results
include empirical CRPS, MAE, interval coverage/width/score at 50/80/90/95%,
joint energy score, a fixed-pair variogram score and CRPS by forecast horizon.
The oracle receives only the last observed state and known generating parameters,
then draws new future innovations independently of the test future.

Post-training linear probes fit on training trajectories and evaluate on test
trajectories. Their inputs are each 4D regularization view and their targets are
the aligned 2D true factors. Event detection uses a linear logistic probe;
dense-event AUROC is undefined and omitted. Low probe scores alone do not prove
absence of nonlinear information. `probe_checks.py` adds phase-specific linear
probes, fixed-budget nonlinear probes (64/64 hidden units, 60 epochs, at most
12000 training rows), and separate probes augmented with context mean/std.
It also verifies that observed-space linear probes recover the synthetic factors.
Probe hyperparameters are fixed without consulting test targets. S3/S4, nonlinear
mixing and multi-seed confirmatory runs remain follow-up stages.

The paired CRPS interaction is `(M2_S2-M1_S2)-(M2_S1-M1_S1)`; positive means the
constraint-associated penalty increases under S2 in this pilot. This does not
alone prove the proposed mechanism. Inspect probe recovery, constraint activity,
optimization stability and oracle calibration before interpreting the effect.

## Run

From the repository root in the existing COFE environment:

```bash
python experiments/speed_innovation/checks.py
CUDA_VISIBLE_DEVICES=2 python -u experiments/speed_innovation/pilot.py --out runs/speed_innovation_pilot
python experiments/speed_innovation/report.py runs/speed_innovation_pilot
CUDA_VISIBLE_DEVICES=2 OPENBLAS_NUM_THREADS=2 python experiments/speed_innovation/probe_checks.py runs/speed_innovation_pilot
```

The output directory must not already exist, preventing accidental overwrite.
Use `tail -f` on the redirected stdout log to see epoch progress. Do not commit
generated datasets, checkpoints or raw predictions to GitHub.

## Completed pilot (2026-11-26)

[Results and numerical evidence](results/pilot_20261126_v1/RESULTS.md) cover all
eight 20-epoch fits and two oracle evaluations. Training code is commit
`5674658a5b0b67b0c638a16f93cf64a958397550`; source hashes were verified after training.

The comparison loss was inactive in every training batch. M1/M3 and M2/M4 best
checkpoints are exactly equal in each condition. The CRPS interaction is
-0.006305; this single-seed pilot does not support the predicted crossover
degradation. Phase-specific and nonlinear probes recover information about both
factors from both views, so a low pooled linear-probe score is not evidence of
missing factor information. These results warrant auditing the paper-to-code
constraint mapping before launching a large confirmatory study.
