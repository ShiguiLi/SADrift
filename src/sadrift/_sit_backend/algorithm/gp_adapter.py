"""Original G02 read lifecycle plus optional synchronized finite branch windows."""
from collections import deque
import math
import torch
from sadrift._sit_backend.difa import PredictionHistory,PredictionRecord
from sadrift._sit_backend.difa_adapter.sit import SiTDiFA,_cfg_output,_log_snr,_merge_stats
from .gp_registry import GP01,GA01,METHODS,PARAMETERS
from .window_branch import WindowAlignment,rms


def clone(value):
    if torch.is_tensor(value):return value.detach().clone()
    if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return tuple(clone(v) for v in value)
    return value


def branch_views(data,raw,remaining,cfg):
    n=len(data); contrast=torch.zeros_like(data)
    contrast[:,:3]=remaining*(raw[:n,:3]-raw[n:,:3])
    return data-(cfg-1.)*contrast,data-cfg*contrast


class WindowSiTDiFA(SiTDiFA):
    def __init__(self,model,method=GP01,chunk_size=None,*,capture=False,scale=1.75):
        if method not in METHODS:raise ValueError('Unknown GP/GA recipe')
        self.method=method;self.capture=capture
        super().__init__(model,scale,PARAMETERS['window_size'],chunk_size,solver='heun')
        self.alignment=WindowAlignment(scale,model.patch_size)

    def reset(self):
        super().reset()
        self.branch_history=(PredictionHistory(3),PredictionHistory(3)) if self.method==GA01 else ()
        self.last_detail=None;self.cfg=None

    def snapshot(self):
        return dict(joint=self.reference.snapshot(),peers=tuple(h.snapshot() for h in self.branch_history),
                    commits=self.reference.commits,peer_commits=tuple(h.commits for h in self.branch_history))

    def commit_pair(self,start,end):
        holders=(self.reference,*self.branch_history)
        # Build every new bounded window before changing any committed state.
        new=[deque((*h.snapshot(),left,right),maxlen=3) for h,left,right in zip(holders,start,end)]
        if len(new)!=len(holders):raise RuntimeError('Incomplete raw observation pair')
        for holder,records in zip(holders,new):
            holder.records=records;holder.commits+=2

    @torch.no_grad()
    def __call__(self,x,t,y,cfg_scale=1.5):
        scalar=self._validate(t,y)
        if self.cfg is not None and self.cfg!=cfg_scale:raise ValueError('CFG changed within a trajectory')
        start=self.pending is None;n=len(x)//2;remaining=1.-scalar
        raw=self.model(torch.cat((x[:n],x[:n]),0),t,y)
        if raw.shape!=x.shape:raise ValueError('Expected four-channel paired SiT velocity')
        prediction=_cfg_output(raw,cfg_scale)
        data=x[:n]+remaining*prediction[:n]
        ell=_log_snr(scalar)
        peers=branch_views(data,raw,remaining,cfg_scale) if self.branch_history else ()
        records=tuple(h.record(value,ell,scalar) for h,value in
                      zip((self.reference,*self.branch_history),(data,*peers)))
        before=self.snapshot()
        read=before if start else self.pending['snapshot']
        endpoint=scalar==1.
        gate=0. if endpoint else 1.-1./(1.+math.exp(-ell))
        info={};parts=[];parents=[];axes=[];deltas=[]
        if endpoint or self.scale<=1. or not read['joint']:
            result=prediction;increment=torch.zeros_like(data)
            if self.capture:parent=axis=delta=torch.zeros_like(data)
        else:
            rows=[]
            for lo in range(0,n,self.chunk):
                hi=min(n,lo+self.chunk)
                sliced=lambda hist: tuple(PredictionRecord(v[lo:hi],level,time) for v,level,time in hist)
                history=sliced(read['joint'])
                local_peers=tuple(v[lo:hi] for v in peers) if peers else None
                local_history=tuple(sliced(h) for h in read['peers']) if peers else None
                q,stats,b,a,delta=self.alignment.refine(data[lo:hi],history,ell,gate,
                    peers=local_peers,peer_histories=local_history)
                parts.append(q);rows.append((hi-lo,stats))
                if self.capture:parents.append(b);axes.append(a);deltas.append(delta)
            increment=torch.cat(parts,0);info=_merge_stats(rows)
            result=torch.cat((prediction[:n]+increment,prediction[n:]),0)
            if self.capture:parent,axis,delta=(torch.cat(v,0) for v in (parents,axes,deltas))
        if not bool(torch.isfinite(result).all()):raise FloatingPointError('Nonfinite window alignment; no commit')
        if self.condition is None:self.condition=y.detach().clone()
        self.cfg=cfg_scale
        if start:
            self.pending=dict(t=scalar,records=records,snapshot=read)
        else:
            self.commit_pair(self.pending['records'],records)
            self.pending=None;self.last_end=scalar;self.stats['intervals']+=1
        self.stats['calls']+=1;self.stats['raw_commits']=self.reference.commits
        self.stats['trace'].append(dict(t=scalar,stage='accepted_start' if start else 'provisional_endpoint',
            method=self.method,endpoint_bypass=endpoint,read_history_times=[r.time for r in read['joint']],
            read_history_count=len(read['joint']),raw_commits=self.reference.commits,
            applied_velocity_correction_RMS=rms(result[:n]-prediction[:n]),
            branch_delta_RMS=info.get('branch_delta_RMS',0.),**{k:v for k,v in info.items() if k!='branch_delta_RMS'}))
        if self.capture:
            self.last_detail=clone(dict(t=scalar,raw=raw,data=data,peers=peers,read=read,
                before=before,after=self.snapshot(),increment=increment,parent_increment=parent,
                static_axis=axis,branch_delta=delta,aligned=result,prediction=prediction,gate=gate))
        return result
