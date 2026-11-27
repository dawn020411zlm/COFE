"""Validate gradient directions and equivalence of the original-loss control."""
import json
from pathlib import Path
from types import SimpleNamespace
import torch
import pilot
import constraint_pilot as new

torch.set_num_threads(2)
rows = []
for coarse, fine in [(.25, .25), (.4, .1), (.1, .4)]:
    for variant in ['original', 'equation13', 'margin_hinge']:
        c, f = torch.tensor(coarse, requires_grad=True), torch.tensor(fine, requires_grad=True)
        loss = (torch.maximum(c-f, c.new_tensor(.2)) if variant == 'original' else
                torch.maximum(f-c, c.new_tensor(.2)) if variant == 'equation13' else torch.relu(.2+f-c))
        dc, df = torch.autograd.grad(loss, (c, f))
        rows.append(dict(variant=variant, coarse=coarse, fine=fine, loss=float(loss),
                         gradient_coarse=float(dc), gradient_fine=float(df)))
        if variant == 'margin_hinge' and coarse-fine < .2:
            assert dc < 0 and df > 0
config = dict(seq_len=128, pred_len=24, patch_len=8, multistep=True, dynamic_dim=128,
              hidden_layers=2, hidden_dim=256, n_vars=4, d_model=128, d_ff=256,
              e_layers=1, dropout=.1, activation='relu', n_heads=8, factor=3, sample_schedule=10)
model = pilot.COFEVAE(SimpleNamespace(**config))
x, y = torch.randn(4, 128, 4), torch.randn(4, 24, 4)
for old_name, new_name in [('M2_full', 'C1_original'), ('M4_no_comparison', 'C0_no_comparison')]:
    torch.manual_seed(42)
    old_loss, _ = pilot.objective(model, x, y, old_name)
    old_grad = torch.autograd.grad(old_loss, tuple(model.parameters()), allow_unused=True)
    torch.manual_seed(42)
    new_loss, _ = new.objective(model, x, y, new_name)
    new_grad = torch.autograd.grad(new_loss, tuple(model.parameters()), allow_unused=True)
    torch.testing.assert_close(old_loss, new_loss)
    for a, b in zip(old_grad, new_grad):
        if a is not None:
            torch.testing.assert_close(a, b)
        else:
            assert b is None
for variant in ['C2_equation13', 'C3_margin_hinge']:
    loss, parts = new.objective(model, x, y, variant)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
print(json.dumps(rows, indent=2))
print('PASS: toy gradient directions, original/control loss and gradient equivalence, variant backward')
