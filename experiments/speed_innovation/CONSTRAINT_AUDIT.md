# Comparison-constraint audit

The supplied paper, page 4, Figure 3 shows max(lambda, rho(coarse)-rho(fine)),
while Equation (13) shows max(lambda, rho(fine)-rho(coarse)). These disagree.
Mapping the coarse branch by the sparse penalty (1-rho(coarse)), the official
code follows Figure 3. Neither the diagram nor the equation specifies a positive
minimum coarse-minus-fine gap when lambda is positive.

Four paired conditions retain the same architecture and sparse penalty 0.01:

- C0_no_comparison: comparison weight zero.
- C1_original: max(0.2, coarse-fine), weight 0.1.
- C2_equation13: max(0.2, fine-coarse), weight 0.1.
- C3_margin_hinge: relu(0.2+fine-coarse), weight 0.1.

C2 is an equation-aligned interpretation, not a confirmed author correction.
C3 is an explicitly new mechanism control, not the official method. All four
use the same sparsity sigmoid, data, initialization, sample budget, model size,
checkpoint selection and 20-epoch training protocol from pilot.py. Use data seed
1 and training seeds 0, 1, 2 on S1/S2: 24 model fits total.

Log the actual comparison gradient norm with respect to estimated residuals,
weighted norm, activation fraction, coarse-minus-fine sparsity gap, calibration,
forecast metrics, and factor probes. A nonzero residual gradient alone does not
establish successful disentanglement: inspect representation recovery and collapse.
The shared trainable noise estimator can itself satisfy the constraint without
identifying physical factors. Positive forecasting results alone are insufficient.

Run constraint_checks.py before launching constraint_pilot.py. The original
comparison and no-comparison controls are tested against pilot.py for loss AND
parameter-gradient equivalence under the same random draw. The default 0.2
margin is an experimental setting, not a verified value from the paper text.

The synthetic generator also has an important theoretical limitation: the two
coordinates of each factor share an innovation-event indicator. Their innovations
are therefore generally dependent, and the construction does not satisfy the
paper's coordinate-wise conditional-independence assumption A2. These experiments
test empirical behavior under controlled frequency/sparsity changes; they are not
a counterexample to the identifiability theorem.
