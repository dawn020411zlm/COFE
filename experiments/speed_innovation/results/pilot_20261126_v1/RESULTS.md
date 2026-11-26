# First-stage pilot results

One data seed and one training seed; exploratory only.

| Condition | Model | CRPS | MAE | 90% coverage | 90% width |
|---|---|---:|---:|---:|---:|
| S1 | Oracle | 0.31711 | 0.43557 | 0.893 | 1.874 |
| S1 | M1_no_constraints | 0.37554 | 0.51723 | 0.886 | 2.128 |
| S1 | M2_full | 0.38084 | 0.52046 | 0.899 | 2.279 |
| S1 | M3_no_sparse | 0.37554 | 0.51723 | 0.886 | 2.128 |
| S1 | M4_no_comparison | 0.38084 | 0.52046 | 0.899 | 2.279 |
| S2 | Oracle | 0.32219 | 0.44034 | 0.887 | 1.873 |
| S2 | M1_no_constraints | 0.38207 | 0.52197 | 0.902 | 2.307 |
| S2 | M2_full | 0.38108 | 0.52252 | 0.878 | 2.117 |
| S2 | M3_no_sparse | 0.38207 | 0.52197 | 0.902 | 2.307 |
| S2 | M4_no_comparison | 0.38108 | 0.52252 | 0.878 | 2.117 |

Paired CRPS interaction: -0.006305.

This pilot uses the official shared-state architecture with two 4D regularization views.
It does not establish identification of independent 2D physical factors.
Check comparison activation in summary.csv before interpreting M2-versus-M4 differences.
All comparison activation fractions zero: True.
All comparison-ablation checkpoint pairs identical: True (provenance_checks.json).
Pooled linear probes ignore patch position and substantially understate recoverable information.
Use factor_recovery_phasewise.png and probe_controls.json for phase-specific and nonlinear controls.
A positive CRPS interaction is the predicted direction for crossover degradation; inspect its sign and replicate before drawing conclusions.
Do not generalize this one-seed result to the paper or to multi-seed performance.
See README.md for data, loss, probe alignment and limitations.
