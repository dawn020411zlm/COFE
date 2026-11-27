"""Post-hoc probe controls; does not select or modify forecasting checkpoints."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import warnings
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning
from pilot import COFEVAE, generate, representations, dump


def main(directory):
    torch.set_num_threads(2)
    root = Path(directory)
    manifest = json.loads((root/'manifest.json').read_text())
    q = np.array(manifest['q_matrix'], dtype='float32')
    args = manifest['args']
    result = {}
    for condition in ['S1', 'S2']:
        data = []
        for split, n in [(0, args['train']), (2, args['test'])]:
            z, _ = generate(n, args['data_seed']*100+split, condition)
            x = z @ q.T
            data.append((x[:, :128], z[:, :24]))
        flat_y = [z.reshape(-1, 4) for _, z in data]
        # Observed-space positive control must recover the true linear mixture.
        control = Ridge(alpha=1e-6).fit(data[0][0][:, :24].reshape(-1, 4), flat_y[0])
        control_score = r2_score(flat_y[1], control.predict(data[1][0][:, :24].reshape(-1, 4)))
        assert control_score > .999
        result[condition] = {'observed_space_positive_control_R2': float(control_score)}
        for variant in ['C0_no_comparison', 'C1_original', 'C2_equation13', 'C3_margin_hinge']:
            model = COFEVAE(SimpleNamespace(**manifest['model'])).cuda()
            model.load_state_dict(torch.load(root/condition/variant/'best.pt', map_location='cuda'))
            reps = [representations(model, x, 'cuda') for x, _ in data]
            variant_result = {}
            for branch in range(2):
                predicted = np.empty_like(data[1][1])
                for phase in range(8):
                    xs = [r[:, branch, phase::8].reshape(-1, 4) for r in reps]
                    ys = [z[:, phase::8].reshape(-1, 4) for _, z in data]
                    reg = make_pipeline(StandardScaler(), Ridge(alpha=1.))
                    reg.fit(xs[0], ys[0])
                    predicted[:, phase::8] = reg.predict(xs[1]).reshape(len(data[1][0]), -1, 4)
                branch_result = {'phasewise_linear_R2': [float(r2_score(flat_y[1][:, k:k+2], predicted.reshape(-1, 4)[:, k:k+2])) for k in [0, 2]]}
                # MLP: phase one-hot features; fixed capacity/budget, training rows only.
                # RevIN context statistics are a separate controlled probe, not model inputs.
                for with_stats in [False, True]:
                    features = []
                    for rep, (x, _) in zip(reps, data):
                        phase = np.broadcast_to(np.eye(8, dtype='float32')[np.arange(24)%8], (len(x), 24, 8))
                        pieces = [rep[:, branch], phase]
                        if with_stats:
                            stats = np.concatenate([x.mean(1), x.std(1)], axis=-1)
                            pieces.append(np.broadcast_to(stats[:, None], (len(x), 24, 8)))
                        features.append(np.concatenate(pieces, axis=-1).reshape(len(x)*24, -1))
                    # Fixed subset independent of held-out targets; never fit on test rows.
                    ix = np.random.default_rng(42).choice(len(features[0]), min(12000, len(features[0])), replace=False)
                    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64),
                                        max_iter=60, random_state=42, batch_size=256,
                                        early_stopping=False, tol=0., n_iter_no_change=61))
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', ConvergenceWarning)
                        mlp.fit(features[0][ix], flat_y[0][ix])
                    pred = mlp.predict(features[1])
                    key = 'mlp_with_context_stats_R2' if with_stats else 'mlp_phase_R2'
                    branch_result[key] = [float(r2_score(flat_y[1][:, k:k+2], pred[:, k:k+2])) for k in [0, 2]]
                variant_result[f'branch_{branch}'] = branch_result
            result[condition][variant] = variant_result
            dump(root/'probe_controls.json', result)
            print('PROBE_DONE', condition, variant, json.dumps(variant_result), flush=True)
            del model
    print('PROBE_CONTROLS_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory')
    main(parser.parse_args().directory)
