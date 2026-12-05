# ETTm2 numerical failure investigation and separate stability cohort

Original attempts are retained under cross_task_results. Failed: B2 seeds0,3;
B2Full seed3. All fail during training forward with invalid Normal location.
The B2 failures occur after epoch0; B2Full seed3 after epoch29.

Instrumentation on original B2 seed0 reproduces epoch0 validation CRPS .125644
and finds transition_z.fc_logvar reaching [-83.5223,84.9403] at global step148,
epoch1, with hidden input maximum599.606. Raw log variance is exponentiated
without bounds in official code; float32 exp overflows around88.72. Exact
overflow tracing is retained in numeric_trace_overflow_s0. A second trace at
the same step148 confirms raw logvar maximum127.8186 (minimum-125.6790), hidden
maximum902.1195, above the float32 exponential overflow limit. This establishes
the direct failure mechanism for B2 seed0; the other two final exceptions alone
do not prove their first failing operation is identical.

An opt-in transition_logvar_bound=20 bounds log variance before exp to [-20,20].
Default None preserves all prior configurations. This changes the family for
extreme latent states, not merely logging; it is a new stability cohort, not
silent replacement of failures. No learning-rate, seed, budget, output-scale
or test-set tuning. No skipping nonfinite batches or substituting nan_to_num.

Check check_logvar_bound.py: exact equality to original in-range; raw logvar100
would overflow, bounded covariance, samples, loss and gradients are finite.
Passing this check does not guarantee all training states will remain stable.

Run all ten ETTm2 B2/B2Full seeds with stability_configs in a separate directory
using retry_failed.py --all-ettm2. Original successful and stable results must
not be pooled. Include original failure rate2/5 versus1/5 and new failure rate.
ETTh2 results are unaffected. Model inputs/data normalization remain official.
