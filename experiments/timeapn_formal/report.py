"""Aggregate completed official runs; auxiliary intervals use a separate draw."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def diagnostics(path):
    with np.load(path, allow_pickle=False) as data:
        y, lo, hi, med = (data[k] for k in ('future', 'q05', 'q95', 'median'))
        result = {}
        for name, sl in [('all', slice(None)), ('first24', slice(0, 24)),
                         ('interior', slice(24, -24)), ('last24', slice(-24, None))]:
            target, lower, upper, center = (a[:, sl, :] for a in (y, lo, hi, med))
            width = upper - lower
            score = width + 20 * np.maximum(lower-target, 0) + 20 * np.maximum(target-upper, 0)
            result[name] = {'coverage90': float(np.mean((target >= lower) & (target <= upper))),
                            'width90': float(width.mean()), 'interval_score90': float(score.mean()),
                            'median_MAE': float(np.abs(target-center).mean())}
        return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out', type=Path)
    p.add_argument('--intervals', action='store_true')
    p.add_argument('--variants', nargs='+', default=['B1', 'B2', 'B3', 'B4', 'C1', 'C2'])
    args = p.parse_args()
    runs, groups = [], {}
    for variant in args.variants:
        for seed in range(5):
            job = args.out / f'{variant}_s{seed}'
            record = {'variant': variant, 'seed': seed, 'state': 'pending'}
            status = job / 'status.json'
            if job.exists():
                record['state'] = 'running'
            if status.exists():
                record.update(json.loads(status.read_text()))
                record['state'] = 'failed' if record['exit_code'] else 'complete'
                metrics = list(job.rglob('horizons_results.csv'))
                if not record['exit_code'] and len(metrics) == 1:
                    with metrics[0].open() as stream:
                        rows = list(csv.DictReader(stream))
                    if len(rows) != 1:
                        raise ValueError(f'Expected single horizon: {metrics[0]}')
                    record.update({key: float(rows[0][key]) for key in ('test_CRPS', 'test_ND')})
                    groups.setdefault(variant, []).append(record)
                    if args.intervals:
                        predictions = metrics[0].parent / 'predictions.npz'
                        if predictions.exists():
                            record['auxiliary_separate_draw'] = diagnostics(predictions)
                elif not record['exit_code']:
                    record['state'] = 'missing_metrics'
            runs.append(record)
    aggregate = {}
    for variant, records in groups.items():
        aggregate[variant] = {'n': len(records), 'all_five_complete': len(records) == 5}
        for metric, reference in [('test_CRPS', .3076), ('test_ND', .3930)]:
            values = np.array([r[metric] for r in records])
            aggregate[variant][metric] = {'mean': float(values.mean()), 'std_ddof0': float(values.std()),
                                         'relative_improvement_vs_history_pct': float(100*(reference-values.mean())/reference)}
    result = {'runs': runs, 'aggregate': aggregate,
              'historical_reference': {'CRPS': [.3076, .0042], 'ND': [.3930, .0058]},
              'note': 'Historical aggregates only; no paired baseline test. Partial groups are preliminary.'}
    (args.out / 'report.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({'states': {s: sum(r['state'] == s for r in runs)
                                for s in sorted({r['state'] for r in runs})},
                      'aggregate': aggregate}, indent=2))


if __name__ == '__main__':
    main()
