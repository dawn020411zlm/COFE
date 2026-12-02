"""TimeAPN-inspired stochastic reconstruction; original COFE stays unchanged.

This is NOT the complete official TimeAPN (no learned DWT or official TCN).
Shapes: B=batch, H=horizon, C=channels, S=Monte Carlo samples.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from mean_reference import COFEVAE, MeanPredictor, local_mean


class IdentityRevIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.register_buffer('affine_weight', torch.ones(channels))
        self.register_buffer('affine_bias', torch.zeros(channels))

    def forward(self, x, mode):
        return x


class AuditedCOFE(COFEVAE):
    def __init__(self, config, correct_scale=False, no_revin=False):
        super().__init__(config)
        self.correct_scale = correct_scale
        self.no_revin = no_revin
        if no_revin:
            self.revin = IdentityRevIN(config.n_vars)

    def decode(self, x_rec, x_pred):
        if not self.correct_scale:
            return super().decode(x_rec, x_pred)
        b = x_rec.shape[0]
        rec = self.decoder_mu(x_rec).reshape(b, -1, self.enc_in)[:, :self.input_len]
        mu = self.decoder_mu(x_pred).reshape(b, -1, self.enc_in)[:, :self.pred_len]
        raw = self.decoder_sigma(x_pred).reshape(b, -1, self.enc_in)[:, :self.pred_len]
        scale = F.softplus(raw) + 1e-6
        rec = self.revin(rec, 'denorm')
        mu = self.revin(mu, 'denorm')
        if not self.no_revin:
            # Distribution push-forward: offsets affect location, never scale.
            scale = scale * self.revin.stdev / (
                self.revin.affine_weight + self.revin.eps**2).abs().clamp_min(1e-6)
        return rec, Normal(mu, scale.clamp_min(1e-6))

    def draws(self, x, count, groups=None):
        rec, pred, prior, _, _ = self.encode(x)
        groups = min(count, self.config.sample_schedule) if groups is None else groups
        samples, states = [], []
        for i in range(groups):
            n = count // groups + int(i < count % groups)
            z = pred + prior.rsample()
            _, dist = self.decode(rec, z)
            samples.append(dist.rsample((n,)))
            states.append(z.mean(1).unsqueeze(0).expand(n, -1, -1))
        return torch.cat(samples), torch.cat(states)

    def sample(self, x, count):
        return self.draws(x, count)[0]


def crps_loss(samples, target):
    s = samples.sort(dim=0).values
    n = len(s)
    coef = (2 * torch.arange(1, n + 1, device=s.device) - n - 1)
    coef = coef.reshape(n, *([1] * (s.ndim - 1)))
    return ((samples - target).abs().mean(0) - (coef * s).sum(0) / n**2).mean()


def spectral_transform(draws, log_gain, delay):
    """Positive channel gain and a shared time displacement across frequencies.

    DC/Nyquist remain real. Circular FFT boundary conditions are an explicit
    approximation, not arbitrary independent per-frequency phase predictions.
    """
    h = draws.shape[-2]
    freq = torch.fft.rfftfreq(h, device=draws.device)
    angle = -2 * math.pi * delay.unsqueeze(-2) * freq.reshape(1, 1, -1, 1)
    mask = torch.ones_like(freq)
    mask[0] = 0
    if h % 2 == 0:
        mask[-1] = 0
    angle = angle * mask.reshape(1, 1, -1, 1)
    rot = torch.polar(torch.ones_like(angle), angle)
    coeff = torch.fft.rfft(draws, dim=-2, norm='ortho')
    return torch.fft.irfft(coeff * rot, n=h, dim=-2, norm='ortho') * log_gain.exp().unsqueeze(-2)


class Reconstruction(nn.Module):
    def __init__(self, config, variant, window=25):
        super().__init__()
        self.variant, self.window = variant, window
        self.horizon, self.channels = config.pred_len, config.n_vars
        self.use_mean = variant.startswith('mean_') or variant.startswith('ap_')
        self.stochastic = variant in ('mean_prob', 'ap_prob', 'ap_independent')
        self.ap = variant.startswith('ap_')
        self.conditional = variant == 'ap_prob'
        self.core = (COFEVAE(config) if variant == 'cofe' else
                     AuditedCOFE(config, correct_scale=variant != 'prior',
                                 no_revin=variant == 'mean_no_revin'))
        if self.use_mean:
            self.mean = MeanPredictor(config.seq_len, config.pred_len, config.n_vars)
            self.knots = 8
            # Same head size for independent/conditional ablations; conditional
            # uses shared sampled latent states, independent uses zero features.
            self.factor = nn.Sequential(nn.Linear(config.dynamic_dim + 4 * config.n_vars, 128),
                                        nn.GELU(), nn.Linear(128, config.n_vars * (self.knots + 4)))
            nn.init.zeros_(self.factor[-1].weight)
            nn.init.zeros_(self.factor[-1].bias)

    def input(self, x):
        return x - local_mean(x, self.window) if self.use_mean else x

    def forward(self, x, count=8):
        if not self.use_mean:
            return self.core.sample(x, count)
        mux = local_mean(x, self.window)
        draws, states = self.core.draws(x - mux, count)
        mean = self.mean(x, mux)
        summary = torch.cat((x.mean(1), x.std(1), mux[:, -1], (x - mux).std(1)), -1)
        summary = summary.unsqueeze(0).expand(count, -1, -1)
        # For nonconditional variants remove the shared latent information.
        condition = states if self.conditional else torch.zeros_like(states)
        raw = self.factor(torch.cat((condition, summary), -1))
        raw = raw.reshape(count, len(x), self.channels, self.knots + 4)
        mu_scale = .01 + .49 * torch.sigmoid(raw[..., :self.knots])
        noise = torch.randn_like(mu_scale) if self.stochastic else torch.zeros_like(mu_scale)
        delta = F.interpolate((noise * mu_scale).reshape(-1, 1, self.knots),
                              size=self.horizon, mode='linear', align_corners=True)
        delta = delta.reshape(count, len(x), self.channels, self.horizon).transpose(-1, -2)
        if self.ap:
            gain_loc = .5 * torch.tanh(raw[..., self.knots])
            delay_loc = 4 * torch.tanh(raw[..., self.knots + 1])
            gain_scale = .01 + .29 * torch.sigmoid(raw[..., self.knots + 2])
            delay_scale = .05 + 1.95 * torch.sigmoid(raw[..., self.knots + 3])
            log_gain, delay = gain_loc, delay_loc
            if self.stochastic:
                log_gain = gain_loc + gain_scale * torch.randn_like(gain_loc)
                delay = delay_loc + delay_scale * torch.randn_like(delay_loc)
            draws = spectral_transform(draws, log_gain, delay)
        return draws + mean.unsqueeze(0) + delta

    def sample(self, x, count):
        return self(x, count)
