"""Summarize a finished pilot without altering its checkpoints or training."""
import argparse
import csv
import json
import hashlib
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from pilot import generate, ROOT


def main(directory):
    root = Path(directory)
    results = json.loads((root/'results.json').read_text())
    manifest = json.loads((root/'manifest.json').read_text())
    conditions = ['S1', 'S2']
    variants = ['Oracle', 'M1_no_constraints', 'M2_full', 'M3_no_sparse', 'M4_no_comparison']
    provenance = {}
    training_commit = '5674658a5b0b67b0c638a16f93cf64a958397550'
    for name, path, key in [('runner', 'experiments/speed_innovation/pilot.py', 'runner_sha256'),
                            ('upstream_model', 'probts/model/nn/prob/COFE.py', 'source_sha256')]:
        content = subprocess.check_output(['git', 'show', f'{training_commit}:{path}'], cwd=ROOT)
        digest = hashlib.sha256(content).hexdigest()
        assert digest == manifest[key], f'Runtime hash mismatch: {name}'
        provenance[name] = {'sha256': digest, 'matches_training_commit': True}
    provenance['training_commit'] = training_commit
    provenance['analysis_commit'] = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    provenance['checkpoint_comparisons'] = {}
    for condition in conditions:
        for a, b in [('M1_no_constraints', 'M3_no_sparse'), ('M2_full', 'M4_no_comparison')]:
            left = torch.load(root/condition/a/'best.pt', map_location='cpu')
            right = torch.load(root/condition/b/'best.pt', map_location='cpu')
            provenance['checkpoint_comparisons'][f'{condition}:{a}=={b}'] = all(torch.equal(left[k], right[k]) for k in left)
    (root/'provenance_checks.json').write_text(json.dumps(provenance, indent=2))
    rows = []
    for condition in conditions:
        for variant in variants:
            result = results[condition][variant]
            row = dict(condition=condition, variant=variant)
            row.update({k: result.get(k) for k in ['CRPS', 'MAE', 'coverage90', 'width90', 'interval_score90', 'energy_score', 'variogram_p05', 'best_epoch']})
            if variant != 'Oracle':
                epochs = [json.loads(line) for line in (root/condition/variant/'epochs.jsonl').read_text().splitlines()]
                row['comparison_active_fraction'] = np.mean([e['comparison_active'] for e in epochs])
                row['nll_active_fraction'] = np.mean([e['nll_active'] for e in epochs])
                row['max_logvar'] = max(e['logvar_max'] for e in epochs)
            rows.append(row)
    with (root/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for i, condition in enumerate(conditions):
        for j, (key, label) in enumerate([('CRPS', 'CRPS (lower is better)'), ('coverage90', '90% interval coverage'), ('width90', '90% interval width')]):
            axes[i, j].bar(np.arange(5), [results[condition][v][key] for v in variants])
            axes[i, j].set_xticks(np.arange(5), ['Oracle', 'M1', 'M2', 'M3', 'M4'])
            axes[i, j].set_title(f'{condition}: {label}')
            if key == 'coverage90':
                axes[i, j].axhline(.9, color='red', ls='--', lw=1)
    fig.suptitle('One-seed pilot: unchanged COFE architecture and loss ablations')
    fig.savefig(root/'forecast_comparison.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for i, condition in enumerate(conditions):
        for j, variant in enumerate(variants[1:]):
            probes = results[condition][variant]['probes']
            matrix = np.array([[probes[f'branch_{b}_factor_{k}']['linear_R2'] for k in range(2)] for b in range(2)])
            axes[i, j].imshow(matrix, vmin=0, vmax=1, cmap='Blues')
            for b in range(2):
                for k in range(2):
                    axes[i, j].text(k, b, f'{matrix[b,k]:.3f}', ha='center', va='center', color='white' if matrix[b,k]>.5 else 'black')
            axes[i, j].set_xticks([0, 1], ['slow factor', 'fast factor'])
            axes[i, j].set_yticks([0, 1], ['z_s view', 'z_f view'])
            axes[i, j].set_title(f'{condition}: M{j+1}')
    fig.suptitle('Held-out linear factor recovery R2 (train-only probe fitting)')
    fig.savefig(root/'factor_recovery.png', dpi=160)
    plt.close(fig)
    if (root/'probe_controls.json').exists():
        controls = json.loads((root/'probe_controls.json').read_text())
        if all(v in controls.get(c, {}) for c in conditions for v in variants[1:]):
            fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
            for i, condition in enumerate(conditions):
                for j, variant in enumerate(variants[1:]):
                    matrix = np.array([controls[condition][variant][f'branch_{b}']['phasewise_linear_R2'] for b in range(2)])
                    axes[i, j].imshow(matrix, vmin=0, vmax=1, cmap='Blues')
                    for b in range(2):
                        for k in range(2):
                            axes[i, j].text(k, b, f'{matrix[b,k]:.3f}', ha='center', va='center', color='white' if matrix[b,k]>.5 else 'black')
                    axes[i, j].set_xticks([0, 1], ['slow factor', 'fast factor'])
                    axes[i, j].set_yticks([0, 1], ['z_s view', 'z_f view'])
                    axes[i, j].set_title(f'{condition}: M{j+1}')
            fig.suptitle('Held-out phase-specific linear R2: accounting for patch position')
            fig.savefig(root/'factor_recovery_phasewise.png', dpi=160)
            plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), constrained_layout=True)
    for i, condition in enumerate(conditions):
        z, events = generate(300, manifest['args']['data_seed']*100, condition)
        for k, name in enumerate(['slow', 'fast']):
            axes[i, 0].plot(z[0, :, 2*k], label=name)
            power = np.mean(np.abs(np.fft.rfft(z[:, :, 2*k]-z[:, :, 2*k].mean(1, keepdims=True)))**2, axis=0)
            axes[i, 1].plot(np.fft.rfftfreq(z.shape[1]), power, label=name)
        axes[i, 0].set_title(f'{condition}: example factors')
        axes[i, 1].set_title(f'{condition}: average power spectrum')
        axes[i, 1].set_xlim(0, .2)
        axes[i, 2].bar(['slow', 'fast'], events.mean((0, 1)))
        axes[i, 2].set_title(f'{condition}: innovation event rate')
        axes[i, 0].legend()
        axes[i, 1].legend()
    fig.savefig(root/'data_validation.png', dpi=160)
    plt.close(fig)
    lines = ['# First-stage pilot results', '', 'One data seed and one training seed; exploratory only.', '',
             '| Condition | Model | CRPS | MAE | 90% coverage | 90% width |', '|---|---|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['condition']} | {r['variant']} | {r['CRPS']:.5f} | {r['MAE']:.5f} | {r['coverage90']:.3f} | {r['width90']:.3f} |")
    lines += ['', f"Paired CRPS interaction: {results['paired_interaction_CRPS']:.6f}.", '',
              'This pilot uses the official shared-state architecture with two 4D regularization views.',
              'It does not establish identification of independent 2D physical factors.',
              'Check comparison activation in summary.csv before interpreting M2-versus-M4 differences.',
              f"All comparison activation fractions zero: {all(r.get('comparison_active_fraction', 0) == 0 for r in rows)}.",
              f"All comparison-ablation checkpoint pairs identical: {all(provenance['checkpoint_comparisons'].values())} (provenance_checks.json).",
              'Pooled linear probes ignore patch position and substantially understate recoverable information.',
              'Use factor_recovery_phasewise.png and probe_controls.json for phase-specific and nonlinear controls.',
              'A positive CRPS interaction is the predicted direction for crossover degradation; inspect its sign and replicate before drawing conclusions.',
              'Do not generalize this one-seed result to the paper or to multi-seed performance.',
              'See README.md for data, loss, probe alignment and limitations.']
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(rows, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    main(parser.parse_args().directory)
