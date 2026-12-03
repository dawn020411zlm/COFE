# Frozen cross-dataset validation

ETTh2 and ETTm2, context96/horizon720, B2 and B2Full, seeds0--4: 20 fits.
No original COFE retraining. No short-term task, new gradient ablation or
stochastic factor head. Preserve each dataset's own official ltsf configuration.
ETTh2: dropout .2, heads8, constraint .1, lr .0005.
ETTm2: dropout .1, heads8, constraint .001, lr .001.
Both: epochs50, train batches100, batch32, samples100, validation-CRPS checkpoint.
Added mean/window/wavelet parameters remain as in ETTh1; no test-driven tuning.

Run `cross_task.py prepare`, then `cross_task.py smoke`, then `cross_task.py launch`.
Only GPU3 was free at setup; other GPUs are reserved for existing work.
Each dataset/variant must pass a train/load/test/predict smoke before launch.
Jobs preserve command/config/source/data hashes, checkpoints, predictions and
exit codes. Output cross_task_results, names dataset_variant_sN. All five seeds
run even if early scores are poor. Historical reference values must be matched
to dataset, never reuse ETTh1's baseline. Select no winner based on a single seed.

Primary comparison: paired seeds B2 versus B2Full within each dataset. Report
CRPS/ND mean and ddof0 standard deviation; 90% coverage/width/interval score by
whole horizon, first/last24 and channel. Exported 5/95 quantiles support 90%
intervals only; 50/80/95% intervals require additional checkpoint inference and
must not be inferred from the 90% interval. Follow up after formal fits.
