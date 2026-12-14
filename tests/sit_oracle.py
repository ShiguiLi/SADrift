"""Independent cached-field stage equations and branch-window oracle."""
from collections import deque
import math
import torch
import torch.nn.functional as F
from sadrift._sit_backend.difa import PredictionRecord
from sadrift._sit_backend.difa_adapter.guidance4 import GuidanceSiTDiFA
from sadrift._sit_backend.difa_adapter.sit import _cfg_output, _log_snr

def exact(a,b):
    if torch.is_tensor(a):return torch.is_tensor(b) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return isinstance(b,(list,tuple)) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b

def rng(device):
    return (torch.get_rng_state().clone(),torch.cuda.get_rng_state(device).clone() if device.type=='cuda' else None)

def error(a,b):return float((a.double()-b.double()).abs().max())/(1+float(b.double().abs().max()))

class Observed:
    def __init__(self,model):self.model=model;self.queries=[];self.outputs=[]
    @property
    def training(self):return self.model.training
    @property
    def patch_size(self):return self.model.patch_size
    def __call__(self,x,t,y):
        self.queries.append(tuple(v.detach().clone() for v in (x,t,y)))
        result=self.model(x,t,y);self.outputs.append(result.detach().clone())
        return result

def branch_oracle(d,peers,histories,ell,gate,axis):
    """Separate loops/5x5 outer-product convolution; no production branch helper."""
    d=d.double();peers=[p.double() for p in peers]
    def components(v):
        low=F.avg_pool2d(v,5,1,2)
        return low,v-low
    current=components(d)
    def align(v):
        total=torch.zeros_like(d)
        for c,o in zip(current,components(v)):
            mc=c.mean((-2,-1),keepdim=True);mo=o.mean((-2,-1),keepdim=True)
            sc=(c-mc).square().mean((-2,-1),keepdim=True).sqrt()
            so=(o-mo).square().mean((-2,-1),keepdim=True).sqrt().clamp_min(1e-6)
            total+=mc+sc*(o-mo)/so
        return total
    inst=(align(peers[0])+align(peers[1]))/2
    # Production softmax is in prediction.dtype, retain only its input precision.
    weights=d.new_tensor([-abs(ell-r[1]) for r in histories[0]]).softmax(0)
    past=torch.zeros_like(d)
    for hist in histories:
        for w,record in zip(weights,hist):past+=.5*w*align(record[0].double())
    z=past-inst;z[:,3:]=0.
    radial=z-(z*d).sum((1,2,3),keepdim=True)/(d.square().sum((1,2,3),keepdim=True)+1e-8)*d
    kernel=d.new_tensor([1.,4.,6.,4.,1.])/16
    matrix=(kernel[:,None]*kernel[None,:]).reshape(1,1,5,5).expand(d.shape[1],1,5,5)
    low=F.conv2d(radial,matrix,padding=2,groups=d.shape[1])
    value=.75*(low+gate*(radial-low))
    dims=(1,2,3);nrm=lambda v:torch.linalg.vector_norm(v,dim=dims,keepdim=True)
    threshold=torch.finfo(axis.dtype).eps*nrm(d)
    valid=(nrm(peers[0]-peers[1])>threshold)&(nrm(peers[0]-peers[1])>0)
    a=axis[:,:3].double();na=nrm(a);av=(na>threshold)&(na>0)
    unit=a/torch.where(av,na,torch.ones_like(na))
    result=value[:,:3]-(value[:,:3]*unit).sum(dims,keepdim=True)*unit
    result=torch.where(av,result,value[:,:3])
    result=torch.cat((result,torch.zeros_like(value[:,3:])),1)
    return torch.where(valid,result,torch.zeros_like(result))

def raw_solver(model,z,labels,nodes):
    x=z.clone();y=torch.cat((labels,torch.full_like(labels,1000)),0)
    ts=torch.linspace(0,1,nodes).to(z.device)
    def field(t,x):
        return _cfg_output(model(torch.cat((x,x),0),torch.ones(2*len(x),device=x.device)*t,y),1.5)[:len(x)]
    for a,b in zip(ts[:-1],ts[1:]):
        h=b-a;v=field(a,x);e=x+h*v*1.
        x=x+h*(v*.5+field(a+h*1.,e)*.5)
    return x

def inspect(observed,sampler,audit):
    errors=[];features=[];joint=deque(maxlen=3);peers=[deque(maxlen=3),deque(maxlen=3)]
    m=None;lag=Q=0.;previous=None;draws=0
    generator=(torch.Generator(device=audit[0]['initial'].device).manual_seed(sampler.stream_seed)
               if sampler.ou else None)
    beta=sampler.drift.beta;factor=sampler.drift.factor
    for i,row in enumerate(audit):
        p=row['plan'];h=p.h;n=len(p.start.raw)//2;t=row['start_detail']['t'];T=row['end_detail']['t']
        x=row['initial'].double();v=p.start.raw.double();ve=row['end'].raw.double()
        F=p.start.aligned.double();Fe=row['end'].aligned.double()
        prior=p.start.raw if m is None else m
        assert exact(prior,p.prior) and p.lag==lag and p.Q==Q
        alpha=factor*(-math.expm1(-sampler.drift.kappa*h))/(sampler.drift.kappa*h)
        a=torch.zeros_like(v) if not lag else (v-prior.double())/lag
        eta=h/(3*(Q/lag+h)) if lag else 0.
        predicted=x+h*F+.5*alpha*h*h*a
        Y=x+h/2*(F+Fe)+factor*eta/2*(h*h*a-h*(ve-v))
        bp=(F-v)+.5*alpha*h*a
        bc=(Fe-ve)-.5*alpha*h*a+factor*eta*(h*a-(ve-v))
        errors.extend((error(row['predicted'],predicted),error(row['proposal'],Y),
                       error(row['proposal'],x+h/2*((v+bp)+(ve+bc)))))
        old_joint=tuple(joint);old_peers=tuple(tuple(v) for v in peers)
        pending=[];pending_peers=[]
        for j,detail in enumerate((row['start_detail'],row['end_detail'])):
            raw=observed.outputs[2*i+j];query=observed.queries[2*i+j]
            state=row['initial'] if not j else row['predicted']
            assert exact(query[0],torch.cat((state[:n],state[:n]),0))
            assert float(query[1][0])==detail['t']
            pred=_cfg_output(raw,1.5);d=state[:n]+(1-detail['t'])*pred[:n]
            assert exact(pred,detail['prediction']) and exact(d,detail['data'])
            assert exact(detail['read']['joint'],old_joint) and exact(detail['read']['peers'],old_peers)
            assert detail['read']['commits']==2*i
            # Both stage evaluations must leave committed windows unchanged.
            assert exact(detail['before'],detail['after'])
            ell=_log_snr(detail['t']);pending.append((d.detach().clone(),ell,detail['t']))
            contrast=torch.zeros_like(d);contrast[:,:3]=(1-detail['t'])*(raw[:n,:3]-raw[n:,:3])
            pair=(d-.5*contrast,d-1.5*contrast)
            assert exact(pair,detail['peers'])
            pending_peers.append(tuple((v.detach().clone(),ell,detail['t']) for v in pair))
            class Cache:
                training=False;patch_size=observed.patch_size
                def __call__(self,*args):return raw
            original=GuidanceSiTDiFA(Cache(),'g02_component_axis',chunk_size=sampler.adapter.chunk)
            original.reference.records.extend(PredictionRecord(*v) for v in old_joint)
            original.last_end=detail['t'];original.condition=query[2].clone()
            parent=original(state,query[1],query[2],1.5)
            assert exact(parent,torch.cat((pred[:n]+detail['parent_increment'],pred[n:]),0))
            assert exact(detail['increment'][:,3:],detail['parent_increment'][:,3:])
            assert torch.count_nonzero(detail['branch_delta'][:,3:])==0
            if i and detail['t']<1:
                oracle=branch_oracle(d,pair,old_peers,ell,detail['gate'],detail['static_axis'])
                features.append(error(detail['branch_delta'],oracle))
            else:assert torch.count_nonzero(detail['increment'])==0
        joint.extend(pending)
        for j in range(2):peers[j].extend([v[j] for v in pending_peers])
        assert exact(row['after']['joint'],tuple(joint))
        assert exact(row['after']['peers'],tuple(tuple(v) for v in peers))
        assert row['after']['commits']==2*(i+1) and row['after']['peer_commits']==(2*(i+1),)*2
        expected_m=p.start.raw if m is None or beta==0 else beta*m+(1-beta)*p.start.raw
        assert exact(row['memory_after'],expected_m)
        Q=h*h+beta*(Q+2*h*lag);lag=h+beta*lag;m=expected_m
        assert row['lag_after']==lag and row['Q_after']==Q
        if sampler.ou:
            u=row['ou']
            if i==len(audit)-1:
                assert u['xi'] is None and u['c_raw'] is None
                assert torch.count_nonzero(u['nu'])==torch.count_nonzero(u['score'])==0
                assert exact(row['accepted'],row['proposal'])
            else:
                xi=torch.randn(row['proposal'][:n].shape,device=x.device,dtype=row['proposal'].dtype,generator=generator)
                assert exact(u['xi'],xi);draws+=1
                if previous is None:c=torch.ones(n,device=x.device,dtype=torch.float64)
                else:
                    pv,px,pnu=previous
                    raw_c=(1+(1-t)*((v[:n]-pv.double())*px.double()).flatten(1).mean(1)/pnu.double())/t
                    errors.append(error(u['c_raw'],raw_c));c=raw_c.clamp(1e-4,4.)
                tau=h**3*(1-alpha)*c
                # Work in double to independently check the defined pre-rounding coefficients.
                gain=1-torch.exp(-tau/2);nu=(1-T)*(1-torch.exp(-tau)).sqrt()
                errors.extend((error(u['c_hat'],c),error(u['tau'],tau),error(u['nu'],nu),error(u['gain'],gain)))
                final=Y[:n]+gain[:,None,None,None]*(1-T)*(T*ve[:n]-Y[:n])+nu[:,None,None,None]*xi.double()
                errors.append(error(row['accepted'][:n],final))
                assert exact(row['accepted'][n:],row['proposal'][n:])
                previous=(row['end'].raw[:n],xi,u['nu'])
        else:assert row['ou'] is None and exact(row['accepted'],row['proposal'])
    if sampler.ou:
        assert exact(generator.get_state(),sampler.ou.generator.get_state())
        assert sampler.ou.draws==draws==len(audit)-1 and sampler.ou.previous is None
    assert sampler.drift.intervals==len(audit) and sampler.adapter.pending is None and sampler.adapter.staged is None
    assert max(errors,default=0)<2e-5,max(errors)
    assert max(features,default=0)<2e-5,max(features)
    return dict(independent_equations=True,raw_EMA_and_probe=True,memory_lifecycle_checked=True,
        terminal_noise_omitted=True,gaussian_stream_exact=True,gaussian_draw_count=draws,
        original_g02_oracle=True,feature_oracle=True,b_equations_checked=True,
        no_reference_replays=True,max_equation_error=max(errors,default=0),max_feature_error=max(features,default=0))
