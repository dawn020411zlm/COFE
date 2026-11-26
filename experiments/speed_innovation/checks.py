"""Small correctness checks before spending GPU time."""
import numpy as np
import torch
from types import SimpleNamespace
from pilot import generate, dynamics, oracle, scores, objective, COFEVAE


def main():
    # CRPS against the quadratic definition, including ties.
    rng = np.random.default_rng(9)
    s = rng.normal(size=(20, 5, 3, 4)).astype('float32')
    y = rng.normal(size=(5, 3, 4)).astype('float32')
    direct = np.abs(s-y).mean()-.5*np.abs(s[:, None]-s[None, :]).mean()
    assert abs(scores(s, y)['CRPS']-direct) < 1e-6
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    x = rng.normal(size=(16, 4))
    draws = oracle(x, q, 'S1', 10000, 1, 2)[:, :, 0]
    _, a = dynamics('S1')
    expected = np.einsum('kij,nkj->nki', a, (x@q).reshape(-1, 2, 2)).reshape(-1, 4)@q.T
    assert np.max(np.abs(draws.mean(0)-expected)) < .015
    assert abs((draws-expected).var()-(1-.98**2)) < .003
    # Verify exact upstream loss equivalence, using the SAME stochastic draw.
    from probts.model.forecaster.prob_forecaster.COFE import COFEModel
    config = dict(seq_len=128, pred_len=24, patch_len=8, multistep=True, dynamic_dim=128,
                  hidden_layers=2, hidden_dim=256, n_vars=4, d_model=128, d_ff=256,
                  e_layers=1, dropout=.1, activation='relu', n_heads=8, factor=3, sample_schedule=10)
    model = COFEVAE(SimpleNamespace(**config))
    class Wrapper:
        pass
    wrapper = Wrapper()
    wrapper.model = model
    wrapper.context_length = 128
    wrapper.forward = model
    wrapper.kld_loss = lambda prior: COFEModel.kld_loss(wrapper, prior)
    wrapper.weight_beta, wrapper.weight_l1, wrapper.weight_con = .01, .01, .1
    x = torch.randn(4, 128, 4)
    y = torch.randn(4, 24, 4)
    torch.manual_seed(21)
    expected = COFEModel.loss(wrapper, SimpleNamespace(past_target_cdf=x, future_target_cdf=y))
    torch.manual_seed(21)
    actual, _ = objective(model, x, y, 'M2_full')
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    print('PASS: empirical CRPS, oracle conditional moments, upstream objective equivalence, finite backward')


if __name__ == '__main__':
    torch.set_num_threads(2)
    main()
