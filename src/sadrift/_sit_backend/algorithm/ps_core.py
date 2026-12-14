"""Raw-start EMA moments and a frozen-coefficient local OU proposal."""
import math
import torch
from .stage_drift import DriftStep
from .ps_registry import PARAMETERS


class EMAStage:
    def __init__(self, beta=.9, kappa=1., strength=.75, legacy_validation=False):
        if not all(math.isfinite(v) for v in (beta,kappa,strength)):
            raise ValueError('Finite stage parameters required')
        if not 0<=beta<1 or kappa<=0 or not 0<=strength<1:
            raise ValueError('Invalid beta, kappa or strength')
        if legacy_validation and beta!=0:
            raise ValueError('Legacy validation requires beta=0')
        self.beta=beta;self.kappa=kappa;self.strength=strength
        self.factor=1. if legacy_validation else strength
        self.m=None;self.ell=0.;self.Q=0.;self.intervals=0

    def begin(self,start,h_tensor):
        h=float(h_tensor)
        if not math.isfinite(h) or h<=0:raise ValueError('Positive finite interval required')
        p=DriftStep(start,h_tensor,h,self.m is None,'raw')
        p.prior=start.raw if self.m is None else self.m
        p.lag=self.ell;p.Q=self.Q;p.M=self.Q/self.ell if self.ell else 0.
        p.alpha=self.factor*(-math.expm1(-self.kappa*h))/(self.kappa*h)
        p.eta_moment=0.
        if not p.native_heun:
            p.acceleration=(start.raw-self.m)/self.ell
            p.history_displacement=.5*h*h*p.acceleration
            # The beta=0 arithmetic preserves the original GA01 stage exactly.
            ratio=h/self.ell
            p.eta_moment=ratio/(3*(1+ratio)) if self.beta==0 else h/(3*(p.M+h))
            p.eta=self.factor*p.eta_moment
        return p

    def next_state(self,p):
        v=p.start.raw
        m=v.detach().clone() if self.m is None or self.beta==0 else self.beta*self.m+(1-self.beta)*v
        ell=p.h+self.beta*self.ell
        Q=p.h*p.h+self.beta*(self.Q+2*p.h*self.ell)
        if not bool(torch.isfinite(m).all()) or not math.isfinite(ell+Q):
            raise FloatingPointError('Nonfinite EMA state')
        return m,ell,Q

    def commit(self,state):
        self.m,self.ell,self.Q=state;self.intervals+=1


class CalibratedOU:
    def __init__(self,device,seed,batch):
        self.stream_seed=(int(seed)+PARAMETERS['gaussian_seed_offset']+10000019*int(batch))%(2**63-1)
        self.generator=torch.Generator(device=device).manual_seed(self.stream_seed)
        self.previous=None;self.draws=0

    def propose(self,Y,v,ve,t,T,h,alpha,terminal):
        """No cache commit here. The caller restores the generator on any failure."""
        zero=torch.zeros(len(Y),device=Y.device,dtype=Y.dtype)
        info=dict(c_raw=None,c_hat=zero.double(),tau=zero.double(),gain=zero,nu=zero,
                  xi=None,score=torch.zeros_like(Y),noise=torch.zeros_like(Y),probe_residual=None)
        if terminal:return Y,info
        if self.previous is None:
            c=torch.full_like(zero,PARAMETERS['c_initial'],dtype=torch.float64)
        else:
            old_ve,xi,nu=self.previous
            if t<=0 or not bool((nu>0).all()):raise ValueError('Invalid previous probe scale')
            residual=v.double()-old_ve.double()
            c_raw=(1+(1-t)*(residual*xi.double()).flatten(1).mean(1)/nu.double())/t
            if not bool(torch.isfinite(c_raw).all()):raise FloatingPointError('Nonfinite Stein probe')
            c=c_raw.clamp(PARAMETERS['c_min'],PARAMETERS['c_max'])
            info.update(c_raw=c_raw,probe_residual=residual)
        tau=h**3*(1-alpha)*c
        gain=(-torch.expm1(-tau/2)).to(Y.dtype)
        nu=((1-T)*torch.sqrt(-torch.expm1(-tau))).to(Y.dtype)
        if not bool((nu>0).all()):raise FloatingPointError('Nonterminal Gaussian scale underflow')
        xi=torch.randn(Y.shape,device=Y.device,dtype=Y.dtype,generator=self.generator)
        score=gain[:,None,None,None]*(1-T)*(T*ve-Y)
        noise=nu[:,None,None,None]*xi
        out=Y+score+noise
        if not bool(torch.isfinite(out).all()):raise FloatingPointError('Nonfinite OU proposal')
        info.update(c_hat=c,tau=tau,gain=gain,nu=nu,xi=xi,score=score,noise=noise)
        return out,info

    def commit(self,ve,info):
        if info['xi'] is None:
            self.previous=None
        else:
            self.previous=(ve.detach(),info['xi'],info['nu'])
            self.draws+=1
