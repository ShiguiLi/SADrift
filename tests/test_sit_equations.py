"""Frozen SiT stage equations, raw histories, terminal behavior and rollback."""
from fractions import Fraction as F
import math
import unittest
from unittest.mock import patch
import torch
from sit_oracle import inspect, exact, Observed, rng
from sadrift._sit_backend.algorithm.ps_registry import PS01, PS02, METHODS, PARAMETERS
from sadrift._sit_backend.algorithm.ps_sampling import RecipeSampler, integrate
from sadrift._sit_backend.algorithm.ps_core import EMAStage, CalibratedOU
from sadrift._sit_backend.algorithm.stage_drift import VelocityObservation, DriftStep
from sadrift._sit_backend.algorithm.window_branch import branch_increment
from sadrift._sit_backend.difa import PredictionRecord


class Tiny(torch.nn.Module):
    patch_size=2
    def forward(self,x,t,y):
        c=y[:,None,None,None]/1000.
        return .17*x+.12*torch.sin(x*(1+.4*c)+.3*t[:,None,None,None])+.03*c*torch.cos(2*x)

class FrozenSiTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);torch.set_grad_enabled(False)
        cls.z=torch.randn(2,4,8,8,generator=torch.Generator().manual_seed(2))
        cls.labels=torch.tensor([11,29]);cls.model=Tiny().eval()

    def test_nonuniform_equations_single_sample(self):
        for method in METHODS:
            ob=Observed(self.model);s=RecipeSampler(ob,method);audit=[]
            integrate(s,self.z[:1],self.labels[:1],5,grid=torch.tensor([0.,.11,.38,.82,1.]),audit=audit)
            inspect(ob,s,audit)

    def test_exact_weight_moments_and_quadratic_time_identity(self):
        # Expand the entire discrete EMA measure with rational arithmetic.
        for beta in (F(0),F(9,10)):
            ell=Q=t=F(0);history=[]
            for i,h in enumerate((F(1,10),F(1,5),F(3,10),F(2,5))):
                if i:
                    self.assertEqual(ell,sum(w*(t-s) for w,s in history))
                    self.assertEqual(Q,sum(w*(t-s)**2 for w,s in history))
                    # g(t)=t^2. This identity concerns exact trajectory quadrature only.
                    m=sum(w*s*s for w,s in history);a=(t*t-m)/ell
                    H=h*h*a/2;B=h*((t+h)**2-t*t)/2
                    eta=h/(3*(Q/ell+h));trap=h*(t*t+(t+h)**2)/2
                    integral=((t+h)**3-t**3)/3
                    self.assertEqual(trap+eta*(H-B),integral)
                    self.assertEqual(trap+F(3,4)*eta*(H-B)-integral,h**3/F(24))
                history=[(F(1),t)] if not history else [(beta*w,s) for w,s in history]+[(1-beta,t)]
                ell,Q=h+beta*ell,h*h+beta*(Q+2*h*ell);t+=h

    def test_affine_raw_velocity_lag(self):
        for beta in (0.,.9):
            c=EMAStage(beta=beta);t=0.
            for h in (.1,.2,.3,.4):
                v=self.z.double()+2*t
                p=c.begin(VelocityObservation(v,v),torch.tensor(h,dtype=torch.float64))
                if c.intervals:torch.testing.assert_close(p.acceleration,torch.full_like(v,2),atol=2e-14,rtol=0)
                c.commit(c.next_state(p));t+=h

    def test_zero_contrast_weak_axis_fourth_channel(self):
        d=self.z;peers=(d+.2*torch.sin(d),d-.3*torch.cos(d))
        hs=tuple(tuple(PredictionRecord(v+.1*torch.sin(2*v),-.7,.4) for _ in range(2)) for v in peers)
        delta,active,info=branch_increment(d,peers,hs,0.,.5,torch.zeros_like(d),1.75)
        self.assertEqual(info['branch_axis3_valid_fraction'],0.)
        self.assertTrue(bool(active.any()));self.assertEqual(int(torch.count_nonzero(delta[:,3:])),0)
        delta,active,_=branch_increment(d,(d,d),hs,0.,.5,torch.zeros_like(d),1.75)
        self.assertEqual(int(torch.count_nonzero(delta)),0);self.assertFalse(bool(active.any()))
        class Same(Tiny):
            def forward(self,x,t,y):return super().forward(x,t,torch.zeros_like(y))
        ob=Observed(Same().eval());s=RecipeSampler(ob,PS01);audit=[]
        integrate(s,self.z,self.labels,5,audit=audit)
        for r in audit:
            for key in ('start_detail','end_detail'):
                self.assertEqual(int(torch.count_nonzero(r[key]['branch_delta'])),0)
                self.assertTrue(exact(r[key]['increment'],r[key]['parent_increment']))

    def test_failure_rolls_back_second_interval_model_and_rng(self):
        class Fail(Tiny):
            def __init__(self):super().__init__();self.calls=0
            def forward(self,x,t,y):
                self.calls+=1;v=super().forward(x,t,y)
                return v*float('nan') if self.calls==4 else v
        s=RecipeSampler(Fail().eval(),PS02);audit=[]
        # Raw data alignment rejects nonfinite inputs before the final field check.
        with self.assertRaises((FloatingPointError,ValueError)):integrate(s,self.z,self.labels,5,audit=audit)
        self.assertEqual(len(audit),1);self.assertEqual(s.drift.intervals,1)
        self.assertTrue(exact(s.adapter.snapshot(),audit[0]['after']))
        self.assertTrue(exact(s.drift.m,audit[0]['memory_after']))
        self.assertEqual(s.stats['calls'],2);self.assertEqual(s.stats['intervals'],1)
        self.assertEqual(len(s.stats['trace']),2);self.assertIsNone(s.adapter.pending)
        g=torch.Generator().manual_seed(s.stream_seed)
        torch.randn(self.z.shape,generator=g)
        self.assertTrue(exact(g.get_state(),s.ou.generator.get_state()))

    def test_failure_after_draw_and_proposal_do_not_commit(self):
        actual=CalibratedOU.propose
        def fail(self,*args,**kwargs):
            actual(self,*args,**kwargs)
            raise FloatingPointError('Injected error after Gaussian draw')
        for target,fn in ((CalibratedOU,fail),(DriftStep,lambda self,x,end:x*float('nan'))):
            s=RecipeSampler(self.model,PS02)
            with patch.object(target,'propose' if target is CalibratedOU else 'accept',fn):
                with self.assertRaises(FloatingPointError):integrate(s,self.z,self.labels,5)
            self.assertEqual(s.adapter.reference.commits,0);self.assertEqual(s.drift.intervals,0)
            self.assertIsNone(s.adapter.pending);self.assertIsNone(s.adapter.staged)
            self.assertIsNone(s.drift.m);self.assertEqual(s.ou.draws,0)
            self.assertTrue(exact(s.ou.generator.get_state(),torch.Generator().manual_seed(s.stream_seed).get_state()))

    def test_gaussian_quadrature_stein_control_variate_and_frozen_ou(self):
        pts=torch.tensor([-math.sqrt(3),0.,math.sqrt(3)],dtype=torch.float64)
        ws=torch.tensor([1/6,2/3,1/6],dtype=torch.float64)
        xi=torch.cartesian_prod(pts,pts);w=(ws[:,None]*ws[None,:]).flatten()
        A=torch.tensor([[.2,.3],[-.1,.4]],dtype=torch.float64)
        mu=torch.tensor([.7,-.2],dtype=torch.float64);nu=.03;t=.4
        v=(mu+nu*xi)@A.T+1
        for cv in (torch.tensor([.1,-.5],dtype=torch.float64),mu@A.T+1):
            c=(1+(1-t)*((v-cv)*xi).mean(1)/nu)/t
            expected=(1+(1-t)*torch.trace(A)/2)/t
            self.assertAlmostEqual(float((w*c).sum()),float(expected),12)
        tau=.01;r=.4;gain=-math.expm1(-tau/2);sigma=r*math.sqrt(-math.expm1(-tau))
        Y=torch.tensor([.2,-.5],dtype=torch.float64);ve=torch.tensor([.8,.1],dtype=torch.float64)
        center=Y+gain*r*((1-r)*ve-Y)
        out=center+sigma*xi;mean=(w[:,None]*out).sum(0)
        cov=((out-mean)*w[:,None]).T@(out-mean)
        torch.testing.assert_close(mean,center,rtol=0,atol=1e-14)
        torch.testing.assert_close(cov,torch.eye(2,dtype=torch.float64)*sigma*sigma,rtol=0,atol=1e-14)
        self.assertAlmostEqual(math.exp(-tau)+(sigma/r)**2,1.,15)

    def test_probe_uses_actual_rounded_nu_and_raw_endpoint(self):
        ob=Observed(self.model);s=RecipeSampler(ob,PS02);a=[]
        integrate(s,self.z,self.labels,5,audit=a)
        prev=a[0];cur=a[1];n=len(self.z);t=cur['start_detail']['t']
        expected=(1+(1-t)*((cur['plan'].start.raw[:n].double()-prev['end'].raw[:n].double())*
            prev['ou']['xi'].double()).flatten(1).mean(1)/prev['ou']['nu'].double())/t
        self.assertTrue(exact(expected,cur['ou']['c_raw']))
        self.assertTrue(all(r['noise_fourth_channel_RMS']>0 for r in s.records[:-1]))
        self.assertEqual(sum(r['gaussian_draws'] for r in s.records),3)

    def test_batch_chunk_independence_and_small_grid_terminal(self):
        for method in METHODS:
            a,_=integrate(RecipeSampler(self.model,method,chunk_size=1),self.z,self.labels,5)
            b,_=integrate(RecipeSampler(self.model,method,chunk_size=2),self.z,self.labels,5)
            torch.testing.assert_close(a,b,atol=2e-6,rtol=2e-6)
        s=RecipeSampler(self.model,PS02);a=[]
        integrate(s,self.z,self.labels,2,audit=a)
        self.assertEqual(s.ou.draws,0);self.assertIsNone(a[0]['ou']['c_raw'])
