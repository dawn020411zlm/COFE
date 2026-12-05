"""Deterministic TimeAPN migration, with isolated scale/sampling controls.

Uses the unmodified official COFE loss and sampling in B1--B4. Haar is an
explicit fixed-wavelet adaptation, not a claim to reproduce TimeAPN's learned
wavelet implementation. No empirical-CRPS training objective is introduced.
"""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from probts.model.forecaster.prob_forecaster.COFE import COFEModel
from probts.model.nn.prob.COFE import COFEVAE


def smooth(x, width=25):
    return F.avg_pool1d(F.pad(x.transpose(1,2),(width//2,width-1-width//2),
                             mode='replicate'),width,1).transpose(1,2)


def wave_mean(x, width=25):
    n=x.shape[1]
    if n%2:x=torch.cat((x,x[:,-1:]),1)
    lo=(x[:,::2]+x[:,1::2])/math.sqrt(2)
    hi=(x[:,::2]-x[:,1::2])/math.sqrt(2)
    lo,hi=smooth(lo,width),smooth(hi,width)
    return torch.stack(((lo+hi)/math.sqrt(2),(lo-hi)/math.sqrt(2)),2).flatten(1,2)[:,:n]


def rotate(x, phase):
    # x [B,H,C] or [B,S,H,C], phase [B,H//2+1,C].
    h=x.shape[-2]
    mask=torch.ones_like(phase)
    mask[:,0]=0
    if h%2==0:mask[:,-1]=0
    phase=phase*mask
    if x.ndim==4:phase=phase[:,None]
    coeff=torch.fft.rfft(x,dim=-2,norm='ortho')
    return torch.fft.irfft(coeff*torch.polar(torch.ones_like(phase),phase),n=h,dim=-2,norm='ortho')


class Identity(nn.Module):
    def forward(self,x,mode):return x


class ScaleOnly(COFEVAE):
    # Inherits ORIGINAL sampling; C1 must not mix C2's change.
    def decode(self,rec,pred):
        b=rec.shape[0]
        rec=self.decoder_mu(rec).reshape(b,-1,self.enc_in)[:,:self.input_len]
        mu=self.decoder_mu(pred).reshape(b,-1,self.enc_in)[:,:self.pred_len]
        raw=self.decoder_sigma(pred).reshape(b,-1,self.enc_in)[:,:self.pred_len]
        scale=(F.softplus(raw)+1e-6)*self.revin.stdev/(
            self.revin.affine_weight+self.revin.eps**2).abs().clamp_min(1e-6)
        return self.revin(rec,'denorm'),Normal(self.revin(mu,'denorm'),scale.clamp_min(1e-6))


class PriorOnly(COFEVAE):
    @torch.no_grad()
    def sample(self,x,num_samples):
        rec,pred,prior,_,_=self.encode(x)
        dists=[self.decode(rec,pred+prior.rsample())[1] for _ in range(self.config.sample_schedule)]
        k=num_samples//self.config.sample_schedule
        samples=[d.rsample((k if i<len(dists)-1 else num_samples-k*i,)) for i,d in enumerate(dists)]
        if num_samples==self.config.sample_schedule:samples=[d.loc[None] for d in dists]
        return torch.cat(samples)


class MeanHead(nn.Module):
    def __init__(self,context,horizon):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(2*context,128),nn.GELU(),nn.Linear(128,horizon))
    def forward(self,x,m):
        anchor=m.mean(1,keepdim=True)
        return self.net(torch.cat((x-anchor,m-anchor),1).transpose(1,2)).transpose(1,2)+anchor


class FormalCOFE(COFEModel):
    def __init__(self,d_model,d_ff,e_layers,dropout,activation,n_heads,factor,patch_len,
                 multistep,dynamic_dim,hidden_layers,hidden_dim,weight_beta=.001,
                 weight_l1=.001,weight_con=.01,zero_threshold=1e-5,sample_schedule=5,
                 variant='B1',mean_window=25,mean_weight=1.,phase_weight=1.,spectral_weight=.1,full_output_loss=False,mean_gradient='both',transition_logvar_bound=None,**kwargs):
        super().__init__(d_model,d_ff,e_layers,dropout,activation,n_heads,factor,patch_len,
                         multistep,dynamic_dim,hidden_layers,hidden_dim,weight_beta,
                         weight_l1,weight_con,zero_threshold,sample_schedule,**kwargs)
        if variant not in ['B1','B2','B3','B4','C1','C2']:raise ValueError(variant)
        self.variant=variant
        if transition_logvar_bound is not None:
            if transition_logvar_bound<=0:raise ValueError('Logvar bound must be positive')
            self.model.transition_z.logvar_bound=float(transition_logvar_bound)
        self.full_output_loss=full_output_loss
        self.mean_gradient=mean_gradient
        if mean_gradient not in ['both','none','mse']:raise ValueError(mean_gradient)
        if mean_gradient!='both' and not full_output_loss:
            raise ValueError('Gradient ablations require full-output loss')
        if full_output_loss and variant!='B2':
            raise ValueError('Full-output loss ablation is restricted to B2')
        self.mean_window=mean_window
        self.mean_weight,self.phase_weight,self.spectral_weight=mean_weight,phase_weight,spectral_weight
        if variant in ['C1','C2']:
            # Same parameter initialization as original model: preserve existing weights.
            cls=ScaleOnly if variant=='C1' else PriorOnly
            self.model.__class__=cls
            return
        self.model.revin=Identity()
        self.time_mean=MeanHead(self.context_length,self.prediction_length)
        if variant!='B1':
            self.wave_mean=MeanHead(self.context_length,self.prediction_length)
            self.mix=nn.Parameter(torch.zeros(()))
        if variant in ['B3','B4']:
            self.phase=nn.Sequential(nn.Linear(2*(self.context_length//2+1),128),
                                     nn.GELU(),nn.Linear(128,self.prediction_length//2+1))
            nn.init.zeros_(self.phase[-1].weight);nn.init.zeros_(self.phase[-1].bias)

    def decompose(self,x):
        tm=smooth(x,self.mean_window)
        if self.variant=='B1':return x-tm,tm,tm,None
        wm=wave_mean(x,self.mean_window)
        a=self.mix.sigmoid()
        m=a*tm+(1-a)*wm
        return x-m,m,tm,wm

    def factors(self,x):
        residual,_,tm,wm=self.decompose(x)
        mh=self.time_mean(x,tm)
        if wm is not None:
            a=self.mix.sigmoid();mh=a*mh+(1-a)*self.wave_mean(x,wm)
        phase=None
        if self.variant in ['B3','B4']:
            z=torch.fft.rfft(residual,dim=1,norm='ortho')
            unit=z/(z.abs()+1e-6)
            phase=math.pi*torch.tanh(self.phase(torch.cat((unit.real,unit.imag),1).transpose(1,2))).transpose(1,2)
        return residual,mh,phase

    def loss(self,batch_data,threshold=1e2):
        if self.variant.startswith('C'):return super().loss(batch_data,threshold)
        x=batch_data.past_target_cdf[:,-self.context_length:]
        y=batch_data.future_target_cdf
        residual,mhat,phase=self.factors(x)
        # Targets constructed only in loss, separately from history; inference never reads y.
        target,mean,_,_=self.decompose(y)
        detached=copy.copy(batch_data)
        detached.past_target_cdf=residual
        # Translation of the output distribution: log p_Y(y) = log p_R(y-mhat).
        # Keep mhat attached so both NLL and forecast MSE train both branches.
        detached.future_target_cdf=y-mhat if self.full_output_loss else target
        # Direct call retains official NLL gate, KL and sparsity weights.
        if self.full_output_loss and self.mean_gradient!='both':
            base=self.gradient_ablation_loss(residual,y,mhat,threshold)
        else:
            base=super().loss(detached,threshold)
        loss=base+self.mean_weight*F.mse_loss(mhat,mean.detach())
        if phase is not None:
            # Train-only auxiliary prediction; no frozen backbone. Circular target
            # compensates the predicted residual, with target/forecast spectra detached.
            _,_,dist,_,_=self.model(residual)
            pred=dist.loc
            zp=torch.fft.rfft(pred.detach(),dim=1,norm='ortho')
            zt=torch.fft.rfft(target.detach(),dim=1,norm='ortho')
            delta=torch.angle(zt*zp.conj())
            energy=zt.abs().detach()
            energy[:,0]=0
            if y.shape[1]%2==0:energy[:,-1]=0
            energy=energy/(energy.mean(1,keepdim=True)+1e-6)
            loss=loss+self.phase_weight*(energy*(1-torch.cos(phase-delta))).mean()
            if self.variant=='B4':
                corrected=rotate(pred,phase)+mhat
                a=torch.fft.rfft(corrected,dim=1,norm='ortho')
                b=torch.fft.rfft(y,dim=1,norm='ortho')
                amp=F.mse_loss(torch.log1p(a.abs()),torch.log1p(b.abs()))
                unit_a=a/(a.abs()+1e-6);unit_b=b/(b.abs()+1e-6)
                circ=(energy*(1-(unit_a*unit_b.conj()).real)).mean()
                loss=loss+self.spectral_weight*(amp+circ)
        return loss

    def gradient_ablation_loss(self,residual,y,mhat,threshold):
        # Mirror the official objective, changing only the mean-target gradients.
        self.model.train()
        rec,prior,dist,slow,fast=self.forward(residual)
        mse_mean=mhat if self.mean_gradient=='mse' else mhat.detach()
        rec_loss=F.mse_loss(rec,residual)+F.mse_loss(dist.loc,y-mse_mean)
        nll=-dist.log_prob(y-mhat.detach()).mean()
        sparsity_s=torch.sigmoid(10.*(1e-5-slow.abs())).mean()
        sparsity_f=torch.sigmoid(10.*(1e-5-fast.abs())).mean()
        gate=1 if nll<threshold else 0
        return (rec_loss+gate*nll+self.weight_beta*self.kld_loss(prior)
                +self.weight_l1*(1-sparsity_s)
                +self.weight_con*max(.2,sparsity_s-sparsity_f))

    @torch.no_grad()
    def forecast(self,batch_data,num_samples=None):
        if self.variant.startswith('C'):return super().forecast(batch_data,num_samples)
        self.eval()
        x=batch_data.past_target_cdf[:,-self.context_length:]
        residual,mean,phase=self.factors(x)
        draws=self.sample_from_distribution(residual,num_samples)
        if phase is not None:draws=rotate(draws,phase)
        return draws+mean[:,None]
