"""GA01 q + lag-matched raw EMA stages, optionally followed by calibrated OU."""
import torch
from sadrift._sit_backend.difa_adapter.sit import _cfg_output
from .gp_registry import GA01
from .gp_adapter import WindowSiTDiFA,clone
from .observation import ObservationTap
from .stage_drift import VelocityObservation
from .window_branch import rms
from .ps_registry import PS01,PS02,METHODS,PARAMETERS,integrator_for
from .ps_core import EMAStage,CalibratedOU


class TransactionalWindow(WindowSiTDiFA):
    """Keep parent q arithmetic; delay its raw pair commit until final acceptance."""
    def __init__(self,*args,**kwargs):
        self.staged=None
        super().__init__(*args,**kwargs)

    def commit_pair(self,start,end):
        if self.staged is not None:raise RuntimeError('Uncommitted raw pair')
        self.staged=(start,end)

    def begin_transaction(self):
        if self.pending is not None or self.staged is not None:raise RuntimeError('Unfinished interval')
        return dict(pending=self.pending,last_end=self.last_end,condition=self.condition,cfg=self.cfg,
                    calls=self.stats['calls'],intervals=self.stats['intervals'],
                    raw_commits=self.stats['raw_commits'],trace_len=len(self.stats['trace']))

    def rollback(self,saved):
        self.staged=None;self.last_detail=None
        for key in ('pending','last_end','condition','cfg'):setattr(self,key,saved[key])
        for key in ('calls','intervals','raw_commits'):self.stats[key]=saved[key]
        del self.stats['trace'][saved['trace_len']:]
        self.alignment.axis.last=None

    def accept_transaction(self):
        if self.staged is None:raise RuntimeError('No completed raw pair')
        super().commit_pair(*self.staged);self.staged=None
        self.stats['raw_commits']=self.reference.commits
        self.stats['trace'][-1]['raw_commits']=self.reference.commits


class RecipeSampler:
    def __init__(self,model,method=PS01,*,solver='recipe',seed=2,batch=0,chunk_size=None,
                 beta=.9,kappa=1.,strength=.75,use_ou=True,_legacy_ga01=False):
        if method not in METHODS or solver!='recipe':raise ValueError('Choose PS01 or PS02')
        self.method=method;self.tap=ObservationTap(model);self.seed=seed;self.batch=batch
        self.drift=EMAStage(beta,kappa,strength,_legacy_ga01)
        self.adapter=TransactionalWindow(self.tap,GA01,chunk_size,scale=1+strength)
        self.stats=self.adapter.stats;self.records=[];self.used=False;self.ou=None
        self.stream_seed=None;self.replay_calls=0;self.use_ou=method==PS02 and use_ou and strength>0


def _raw_bypass(sampler,z,labels,times,cfg_scale,trace):
    """Exact native Heun arithmetic, no window/EMA work or private generator."""
    x=z.clone();y=torch.cat((labels,torch.full_like(labels,1000)),0)
    def field(t,state):
        raw=sampler.tap(torch.cat((state,state),0),torch.ones(2*len(x),device=x.device)*t,y)
        sampler.tap.last=None
        return _cfg_output(raw,cfg_scale)[:len(x)]
    for i,(a,b) in enumerate(zip(times[:-1],times[1:])):
        h=b-a;v=field(a,x);e=x+h*v*1.
        x=x+h*(v*.5+field(a+h*1.,e)*.5)
        if not bool(torch.isfinite(x).all()):raise FloatingPointError('Nonfinite raw Heun output')
        sampler.records.append(dict(interval=i,strength_zero=True,gaussian_draws=0))
        if trace is not None:trace.append(x.detach().clone())
    return x,sampler.tap.calls


@torch.no_grad()
def integrate(sampler,z,labels,nodes,*,cfg_scale=1.5,trace=None,grid=None,audit=None):
    if sampler.used or nodes<2:raise ValueError('Use a fresh sampler and at least two nodes')
    sampler.used=True;sampler.adapter.capture=audit is not None
    times=torch.linspace(0,1,nodes).to(z.device) if grid is None else grid.to(z.device)
    if len(times)!=nodes or float(times[0])!=0 or float(times[-1])!=1 or not bool((times[1:]>times[:-1]).all()):
        raise ValueError('Expected increasing 0-to-1 grid')
    if z.ndim!=4 or z.shape[1]!=4 or len(labels)!=len(z):raise ValueError('Expected four-channel latents and labels')
    if sampler.drift.strength==0:return _raw_bypass(sampler,z,labels,times,cfg_scale,trace)
    if sampler.use_ou:
        sampler.ou=CalibratedOU(z.device,sampler.seed,sampler.batch)
        sampler.stream_seed=sampler.ou.stream_seed
    x=torch.cat((z,z),0);n=len(z);y=torch.cat((labels,torch.full_like(labels,1000)),0)
    def observe(t,state):
        ts=torch.ones(len(state),device=state.device)*t
        before=sampler.tap.calls
        aligned=sampler.adapter(state,ts,y,cfg_scale)
        if sampler.tap.calls!=before+1:raise RuntimeError('One paired-CFG call per stage required')
        raw=_cfg_output(sampler.tap.last,cfg_scale);sampler.tap.last=None
        return VelocityObservation(raw,aligned),sampler.adapter.last_detail
    for i,(t0,t1) in enumerate(zip(times[:-1],times[1:])):
        saved=sampler.adapter.begin_transaction()
        saved_rng=sampler.ou.generator.get_state() if sampler.ou else None
        try:
            start,sd=observe(t0,x);p=sampler.drift.begin(start,t1-t0)
            E=p.predict(x)
            if not bool(torch.isfinite(E).all()):raise FloatingPointError('Nonfinite stage predictor')
            end,ed=observe(p.endpoint_time(t0,t1),E);Y=p.accept(x,end)
            if not bool(torch.isfinite(Y).all()):raise FloatingPointError('Nonfinite stage acceptance')
            final=Y;ou_info=None
            if sampler.ou:
                conditional,ou_info=sampler.ou.propose(Y[:n],start.raw[:n],end.raw[:n],
                    float(t0),float(t1),p.h,p.alpha,i==nodes-2)
                final=torch.cat((conditional,Y[n:]),0)
            if not bool(torch.isfinite(final).all()):raise FloatingPointError('Nonfinite accepted state')
            next_ema=sampler.drift.next_state(p)
        except Exception:
            sampler.adapter.rollback(saved);sampler.tap.last=None
            if sampler.ou:sampler.ou.generator.set_state(saved_rng)
            raise
        sampler.adapter.accept_transaction();sampler.drift.commit(next_ema)
        if sampler.ou:sampler.ou.commit(end.raw[:n],ou_info)
        bp=p.predictor_components();bc=p.corrector_components(end)
        row=dict(interval=i,t=float(t0),endpoint_time=float(t1),h=p.h,method=sampler.method,
            integrator=integrator_for(sampler.method),region='cold' if i==0 else 'terminal' if i==nodes-2 else 'warm',
            alpha=p.alpha,eta=p.eta_moment,effective_eta=p.eta,lag=p.lag,Q=p.Q,M=p.M,
            raw_residual_RMS=rms(start.raw[:n]-p.prior[:n]),
            raw_acceleration_RMS=0. if p.acceleration is None else rms(p.acceleration[:n]),
            q_start_RMS=rms(start.alignment[:n]),q_endpoint_RMS=rms(end.alignment[:n]),
            predictor_history_RMS=rms(bp['history'][:n]),
            corrector_adjustment_RMS=rms(p.adjustment[:n]),b_correct_history_RMS=rms(bc['history'][:n]),
            accepted_displacement_RMS=rms(final[:n]-x[:n]),raw_commits=sampler.adapter.reference.commits,
            ema_commits=sampler.drift.intervals,reference_replay_calls=0,gaussian_draws=0,
            score_drift_RMS=0.,noise_RMS=0.,noise_fourth_channel_RMS=0.,nu_mean=0.,nu_min=0.,nu_max=0.,
            c_hat_mean=0.,c_low_fraction=0.,c_high_fraction=0.,probe_active=False)
        if ou_info is not None:
            u=ou_info;c=u['c_raw']
            row.update(gaussian_draws=int(u['xi'] is not None),score_drift_RMS=rms(u['score']),noise_RMS=rms(u['noise']),
                noise_fourth_channel_RMS=rms(u['noise'][:,3:]),nu_mean=float(u['nu'].mean()),
                nu_min=float(u['nu'].min()),nu_max=float(u['nu'].max()),tau_mean=float(u['tau'].mean()),
                c_hat_mean=float(u['c_hat'].mean()),probe_active=c is not None,
                probe_residual_RMS=0. if u['probe_residual'] is None else rms(u['probe_residual']))
            if c is not None:row.update(c_raw_mean=float(c.mean()),c_raw_min=float(c.min()),c_raw_max=float(c.max()),
                c_low_fraction=float((c<PARAMETERS['c_min']).double().mean()),
                c_high_fraction=float((c>PARAMETERS['c_max']).double().mean()))
        sampler.records.append(row)
        if audit is not None:
            audit.append(dict(plan=p,end=end,initial=x.detach().clone(),predicted=E.detach().clone(),
                proposal=Y.detach().clone(),accepted=final.detach().clone(),start_detail=sd,end_detail=ed,
                after=clone(sampler.adapter.snapshot()),memory_after=sampler.drift.m.detach().clone(),
                lag_after=sampler.drift.ell,Q_after=sampler.drift.Q,ou=clone(ou_info)))
        x=final
        if trace is not None:trace.append(x[:n].detach().clone())
    return x[:n],sampler.tap.calls
