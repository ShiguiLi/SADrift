"""Stage-aware b: alignment + historical prediction + feedback correction.

Materialized b tensors expose the mathematical interface. Predict/accept use
an algebraically compensated accumulation to retain the source FP order.
The module never calls a model or updates the alignment observation memory.
"""
from dataclasses import dataclass
import math
import torch
from .recipes import BASE,L01,PC01,PC02,PC03,PRED,BD01,BD02,METHODS,PARAMETERS


@dataclass(frozen=True)
class VelocityObservation:
    raw: torch.Tensor
    aligned: torch.Tensor

    @property
    def alignment(self):return self.aligned-self.raw


@dataclass
class DriftStep:
    start: VelocityObservation
    h_tensor: torch.Tensor
    h: float
    native_heun: bool
    history_coordinate: str
    acceleration: object=None
    alpha: float=0.
    eta: float=0.
    history_displacement: object=None
    adjustment: object=None
    correction_coordinate: object=None
    correction_acceleration: object=None
    correction_displacement: object=None

    def predictor_components(self):
        q=self.start.alignment
        history=(.5*self.alpha*self.h*self.acceleration if self.acceleration is not None else torch.zeros_like(q))
        return dict(alignment=q,history=history)

    def predictor_drift(self):
        p=self.predictor_components()
        return p['alignment']+p['history']

    def stage_difference(self,end):
        if (self.correction_coordinate or self.history_coordinate)=='refined':return end.aligned-self.start.aligned
        return end.raw-self.start.raw

    def corrector_components(self,end):
        q=end.alignment
        if self.acceleration is None:
            prediction_cancel=history=feedback=torch.zeros_like(q)
        else:
            prediction_cancel=-.5*self.alpha*self.h*self.acceleration
            A=self.acceleration if self.correction_acceleration is None else self.correction_acceleration
            history=self.eta*self.h*A
            feedback=-self.eta*self.stage_difference(end)
        return dict(alignment=q,prediction_cancel=prediction_cancel,history=history,feedback=feedback)

    def corrector_drift(self,end):
        p=self.corrector_components(end)
        return p['alignment']+p['prediction_cancel']+p['history']+p['feedback']

    def predict(self,x):
        """x+h*(v+b_P), factored to retain previous prediction arithmetic."""
        if self.native_heun:
            # torchdiffeq rk2_step_func's actual multiplication order.
            return x+self.h_tensor*self.start.aligned*1.
        euler=x+self.h_tensor*self.start.aligned
        return euler+self.alpha*self.history_displacement

    def endpoint_time(self,t0,t1):
        # Cold/source Heun evaluates t0+dt, the warm PECE source uses t1.
        return t0+self.h_tensor*1. if self.native_heun else t1

    def accept(self,x,end):
        """Heun(v+b_P,v+b_C) after exact cancellation of repeated prediction.

Keeping this factored form avoids rounding q=F-v and b_P/b_C into the
model field used by the original implementation. It also avoids adding
the prediction displacement twice.
"""
        if self.native_heun:
            self.adjustment=torch.zeros_like(self.start.aligned)
            dy=self.h_tensor*(self.start.aligned*.5+end.aligned*.5)
            return x+dy
        if self.eta==0.:
            self.adjustment=torch.zeros_like(self.start.aligned)
            return x+.5*self.h_tensor*(self.start.aligned+end.aligned)
        stage_displacement=.5*self.h_tensor*self.stage_difference(end)
        H=self.history_displacement if self.correction_displacement is None else self.correction_displacement
        self.adjustment=self.eta*(H-stage_displacement)
        return x+.5*self.h_tensor*(self.start.aligned+end.aligned)+self.adjustment


class StageDrift:
    """Own numeric history and stage drifts; q owns its separate raw memories."""
    def __init__(self,method):
        if method not in METHODS:raise ValueError('Unknown converted method')
        self.method=method
        self.history_coordinate=('refined' if method in (PC02,BD01) else 'raw' if method in (PC01,PC03,PRED,BD02) else 'none')
        self.correction_coordinate=('raw' if method==BD01 else 'refined' if method==BD02 else self.history_coordinate)
        self.previous_correction=None
        self.previous=None;self.previous_h=None;self.pending=None;self.intervals=0

    def begin(self,start,h_tensor):
        if self.pending is not None:raise RuntimeError('Previous drift interval not committed')
        h=float(h_tensor)
        if not math.isfinite(h) or h<=0:raise ValueError('Expected positive time increment')
        native=self.history_coordinate=='none' or self.previous is None
        plan=DriftStep(start,h_tensor,h,native,self.history_coordinate)
        if self.method in (BD01,BD02):plan.correction_coordinate=self.correction_coordinate
        if not native:
            current=start.aligned if self.history_coordinate=='refined' else start.raw
            plan.acceleration=(current-self.previous)/self.previous_h
            plan.alpha=-math.expm1(-PARAMETERS['kappa']*h)/(PARAMETERS['kappa']*h)
            plan.history_displacement=.5*h*h*plan.acceleration
            ratio=h/self.previous_h
            plan.eta=0. if self.method==PRED else ratio/(3*(1+ratio))
            if self.method in (BD01,BD02):
                correction=start.aligned if self.correction_coordinate=='refined' else start.raw
                plan.correction_acceleration=(correction-self.previous_correction)/self.previous_h
                plan.correction_displacement=.5*h*h*plan.correction_acceleration
        self.pending=plan
        return plan

    def commit(self,plan):
        if self.pending is not plan:raise RuntimeError('Invalid drift commit')
        if self.history_coordinate!='none':
            # Deliberately cache v or F, never v+b_P.
            origin=plan.start.aligned if self.history_coordinate=='refined' else plan.start.raw
            self.previous=origin.detach().clone()
            if self.method in (BD01,BD02):
                correction=plan.start.aligned if self.correction_coordinate=='refined' else plan.start.raw
                self.previous_correction=correction.detach().clone()
        self.previous_h=plan.h;self.intervals+=1;self.pending=None
