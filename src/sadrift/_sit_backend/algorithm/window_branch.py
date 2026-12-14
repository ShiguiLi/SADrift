"""GA01 finite-window branch innovation; all inputs are already-computed data views."""
import torch
import torch.nn.functional as F
from sadrift._sit_backend.difa.guidance4 import GuidanceDiFA
from sadrift._sit_backend.difa.unified import _aligned_values, binomial_filter
from sadrift._sit_backend.difa.universal4 import radial_residual

DIMS = (1, 2, 3)


def norm(x):
    return torch.linalg.vector_norm(x, dim=DIMS, keepdim=True)


def rms(x):
    return float(x.to(torch.float64).square().mean().sqrt())


def instant_anchor(prediction, peers):
    """Original views3.instant_anchor arithmetic, without its unrelated parent imports."""
    old = torch.stack(peers, dim=1)
    batch,count,channels,height,width = old.shape
    low = F.avg_pool2d(prediction,5,1,2)
    old_low = F.avg_pool2d(old.reshape(batch*count,channels,height,width),5,1,2).reshape_as(old)
    aligned_low,_ = _aligned_values(low,old_low)
    aligned_high,_ = _aligned_values(prediction-low,old-old_low)
    return (aligned_low+aligned_high).mean(1)


def past_anchor(prediction, histories, log_snr):
    """Equal branch weights and per-observation log-SNR softmax; no compression."""
    if len(histories) != 2 or not histories[0] or len(histories[0]) != len(histories[1]):
        raise ValueError('Two synchronized nonempty branch windows are required')
    levels = [r.log_snr for r in histories[0]]
    if levels != [r.log_snr for r in histories[1]]:
        raise ValueError('Branch windows have different levels')
    weights = prediction.new_tensor([-abs(log_snr-v) for v in levels]).softmax(0)
    low = F.avg_pool2d(prediction, 5, 1, 2)
    anchors = []
    for history in histories:
        old = torch.stack([r.prediction for r in history], 1)
        b,k,c,h,w = old.shape
        old_low = F.avg_pool2d(old.reshape(b*k,c,h,w),5,1,2).reshape_as(old)
        aligned_low, _ = _aligned_values(low, old_low)
        aligned_high, _ = _aligned_values(prediction-low, old-old_low)
        anchors.append(((aligned_low+aligned_high)*weights[None,:,None,None,None]).sum(1))
    return .5*(anchors[0]+anchors[1])


def branch_increment(prediction, peers, histories, log_snr, gate, axis, scale):
    """Return a new delta, zero on channel 3; fixed full-CHW radial operator."""
    dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
    d = prediction.to(dtype)
    peers = tuple(p.to(dtype) for p in peers)
    response = peers[0]-peers[1]
    eps = torch.finfo(prediction.dtype).eps
    threshold = eps*norm(d)
    valid = (norm(response)>threshold) & (norm(response)>0.)
    current = instant_anchor(d, peers)
    previous = past_anchor(d, histories, log_snr)
    z = previous-current
    z = z.clone(); z[:,3:] = 0.
    radial = radial_residual(z,d)
    filtered = binomial_filter(radial)
    delta0 = (scale-1.)*(filtered+gate*(radial-filtered))
    a3 = axis[:,:3].to(dtype)
    na = norm(a3)
    axis_valid = (na>threshold) & (na>0.)
    unit = a3/torch.where(axis_valid,na,torch.ones_like(na))
    delta3 = delta0[:,:3]
    projected = delta3-(delta3*unit).sum(DIMS,keepdim=True)*unit
    delta3 = torch.where(axis_valid,projected,delta3)
    delta = torch.cat((delta3,torch.zeros_like(delta0[:,3:])),1)
    delta = torch.where(valid,delta,torch.zeros_like(delta))
    if not bool(torch.isfinite(delta).all()):
        raise FloatingPointError('Nonfinite GA01 branch innovation')
    active = valid & (norm(delta)>threshold)
    info = dict(branch_delta_RMS=rms(delta),branch_active_fraction=float(active.float().mean()),
        branch_contrast_valid_fraction=float(valid.float().mean()),
        branch_axis3_valid_fraction=float(axis_valid.float().mean()),
        branch_static_axis_dot_absmax=float(torch.where(axis_valid,
            (delta[:,:3]*unit).sum(DIMS,keepdim=True),torch.zeros_like(na)).abs().max()))
    return delta,active,info


class StaticCapture:
    """Capture the static axis computed inside original G02, without a replay."""
    def __init__(self, parent):
        self.parent=parent; self.last=None

    def refine(self,*args,**kwargs):
        result=self.parent.refine(*args,**kwargs)
        self.last=result.correction
        return result


class WindowAlignment:
    def __init__(self, scale=1.75, group_size=2):
        self.scale=scale
        self.g02=GuidanceDiFA('g02_component_axis',scale,group_size)
        self.axis=StaticCapture(self.g02.static)
        self.g02.static=self.axis

    def refine(self,d,history,log_snr,gate,*,peers=None,peer_histories=None):
        self.axis.last=None
        result=self.g02.refine(d,history,log_snr=log_snr,high_frequency_weight=gate)
        parent=result.correction
        axis=self.axis.last
        if axis is None:
            raise RuntimeError('Original G02 did not expose its static axis')
        info=dict(result.diagnostics,branch_delta_RMS=0.,branch_active_fraction=0.)
        delta=torch.zeros_like(d)
        if peers is None or not history or self.scale<=1.:
            return parent,info,parent,axis,delta
        delta,active,extra=branch_increment(d,peers,peer_histories,log_snr,gate,axis,self.scale)
        proposal=parent.to(delta.dtype)+delta
        rounded=(d+proposal.to(d.dtype))-d
        q=torch.where(active,rounded,parent)
        # Full-CHW radial projection can regenerate channel 3: final copy is required.
        q=q.clone();q[:,3:]=parent[:,3:]
        info.update(extra)
        return q,info,parent,axis,delta
