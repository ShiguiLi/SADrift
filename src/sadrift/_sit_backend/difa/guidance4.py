# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""Four data-prediction guidance constructions; no integration-method input.

These are geometric hypotheses, not confidence or denoising-error estimators.
All inner products are per sample over CHW. The caller owns schedule conversion,
accepted-history selection, and rollback when its solver rejects an evaluation.
"""
import math

import torch

from .core import DiFA, Refinement
from .unified import UnifiedDiFA, binomial_filter, exponential_linear_weights
from .universal4 import build_anchors, correction_from_anchor, radial_residual


METHODS = ('g01_memory_axis', 'g02_component_axis',
           'g03_tangent_innovation', 'g04_norm_envelope')
_DIMS = (1, 2, 3)


def _norm(value):
    return torch.linalg.vector_norm(value, dim=_DIMS, keepdim=True)


def _dot(left, right):
    return (left * right).sum(_DIMS, keepdim=True)


def _rms(value):
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    return float(value.to(dtype).square().mean().sqrt())


class LogSNRMemory:
    """Exponential integral of piecewise-linear standardized raw observations.

    tau=1 in log-SNR units. A repeated level replaces the last observation but
    adds neither integration mass nor an interval. This permits a solver to
    commit its accepted raw observations without teaching this state object
    about stages. snapshot/restore support a caller's transaction or rollback;
    tensors in snapshots must be treated as read-only.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.moments = None
        self.mass = 0.
        self.last_level = None
        self.last_shapes = None
        self.intervals = 0
        self.observations = 0

    def snapshot(self):
        return (self.moments, self.mass, self.last_level, self.last_shapes,
                self.intervals, self.observations)

    def restore(self, state):
        (self.moments, self.mass, self.last_level, self.last_shapes,
         self.intervals, self.observations) = state

    @torch.no_grad()
    def commit(self, level, shapes):
        level = float(level)
        if not math.isfinite(level) or len(shapes) != 2:
            raise ValueError('Expected finite log-SNR and two standardized components')
        if not all(value.ndim == 4 and value.is_floating_point()
                   and bool(torch.isfinite(value).all()) for value in shapes):
            raise ValueError('Memory observations must be finite floating BCHW tensors')
        if shapes[0].shape != shapes[1].shape:
            raise ValueError('Memory components must have matching shapes')
        if self.last_shapes is not None:
            for value, previous in zip(shapes, self.last_shapes):
                if (value.shape, value.dtype, value.device) != (
                        previous.shape, previous.dtype, previous.device):
                    raise ValueError('Memory observation shape, dtype or device changed')
        if self.last_level is not None and level < self.last_level:
            raise ValueError('Memory requires nondecreasing committed log-SNR; restore before retry')
        moments, mass = self.moments, self.mass
        integrated = self.last_level is not None and level > self.last_level
        if integrated:
            old, left, right = exponential_linear_weights(level - self.last_level)
            observed = tuple(left*z0 + right*z1 for z0, z1 in zip(self.last_shapes, shapes))
            moments = observed if moments is None else tuple(
                old*previous + value for previous, value in zip(moments, observed))
            mass = old*mass + left + right
            if not all(bool(torch.isfinite(value).all()) for value in moments):
                raise RuntimeError('Nonfinite memory update; state was not changed')
        # Clone the two latest observations to prevent caller mutation of history.
        saved_shapes = tuple(value.detach().clone() for value in shapes)
        self.moments, self.mass = moments, mass
        self.last_level, self.last_shapes = level, saved_shapes
        self.intervals += int(integrated)
        self.observations += 1


def _pair_geometry(axis, transported, prediction):
    """Compute Q02 innovation, with the previous per-sample small-axis rule."""
    dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
    a, t, d = (value.to(dtype) for value in (axis, transported, prediction))
    na, nt, nd = _norm(a), _norm(t), _norm(d)
    if not all(bool(torch.isfinite(value).all()) for value in (a, t, d, na, nt, nd)):
        raise RuntimeError('Nonfinite guidance geometry')
    threshold = torch.finfo(prediction.dtype).eps * nd
    valid = (na > threshold) & (nt > threshold) & (na > 0.) & (nt > 0.)
    safe = torch.where(valid, na, torch.ones_like(na))
    unit = a / safe
    innovation = t - _dot(t, unit)*unit
    innovation = torch.where(valid, innovation, torch.zeros_like(innovation))
    return a, t, d, unit, innovation, valid, na, nt, nd


def _filtered_component(deviation, prediction, scale, gate):
    # The common full prediction d is the radial axis for BOTH components.
    residual = radial_residual(deviation, prediction)
    low = binomial_filter(residual)
    return (scale - 1.)*(low + gate*(residual - low))


class GuidanceDiFA(DiFA):
    def __init__(self, method, guide_scale=1.75, group_size=2):
        if method not in METHODS:
            raise ValueError('Unknown guidance4 candidate: ' + str(method))
        super().__init__(guide_scale, group_size)
        self.method = method
        self.static = UnifiedDiFA('band_binomial', guide_scale, group_size)
        self.memory_base = UnifiedDiFA('logsnr_memory', guide_scale, group_size)

    @torch.no_grad()
    def refine(self, prediction, history=(), *, log_snr, high_frequency_weight,
               memory=None, mass=0.):
        if prediction.ndim != 4 or not prediction.is_floating_point():
            raise ValueError('Expected floating prediction[B,C,H,W]')
        if min(prediction.shape) < 1:
            raise ValueError('Prediction dimensions must be nonempty')
        if any(size % self.group_size for size in prediction.shape[-2:]):
            raise ValueError('Spatial shape must be divisible by group_size')
        if not math.isfinite(log_snr) or not 0. <= high_frequency_weight <= 1.:
            raise ValueError('Invalid schedule values')
        if not math.isfinite(mass) or mass < 0.:
            raise ValueError('Invalid memory mass')
        if self.method != 'g01_memory_axis' and (memory is not None or mass != 0.):
            raise ValueError('Only G01 uses continuous memory')
        if not bool(torch.isfinite(prediction).all()):
            raise ValueError('Prediction must be finite')
        for record in history:
            value, level = record[:2]
            if (value.shape, value.dtype, value.device) != (
                    prediction.shape, prediction.dtype, prediction.device):
                raise ValueError('History must match prediction shape, dtype and device')
            if not math.isfinite(level) or not bool(torch.isfinite(value).all()):
                raise ValueError('Historical prediction/log-SNR must be finite')
        memory_ready = memory is not None and mass > 0.
        if memory is not None:
            if len(memory) != 2:
                raise ValueError('Expected two component memory moments')
            for value in memory:
                if (value.shape, value.dtype, value.device) != (
                        prediction.shape, prediction.dtype, prediction.device):
                    raise ValueError('Memory must match prediction shape, dtype and device')
                if not bool(torch.isfinite(value).all()):
                    raise ValueError('Memory moments must be finite')
        if self.method == 'g01_memory_axis' and memory_ready:
            base = self.memory_base.refine(
                prediction, (), log_snr=log_snr, high_frequency_weight=high_frequency_weight,
                memory=memory, mass=mass)
        else:
            base = self.static.refine(prediction, history, log_snr=log_snr,
                                      high_frequency_weight=high_frequency_weight)
        info = dict(base.diagnostics)
        info.update(history_count=len(history), guidance_transport_active=0.,
                    guidance_pair_valid_fraction=0., guidance_fallback_fraction=0.)
        if self.method == 'g01_memory_axis':
            info.update(guidance_memory_ready=float(memory_ready),
                        guidance_memory_fallback=float(not memory_ready),
                        guidance_memory_mass=mass)
            if not memory_ready:
                # A cold start does not silently substitute Q02 for G01.
                return Refinement(base.correction, info)
        if not history or self.guide_scale <= 1.:
            return Refinement(base.correction, info)

        components, static, predicted, transported, eta, extra = build_anchors(
            prediction, history, log_snr=log_snr, group_size=self.group_size)
        info.update(extra)
        info['guidance_transport_active'] = float(eta > 0.)
        if eta == 0.:
            # Preserve exact U01 (G02..04), or exact U02 (G01 with memory).
            return Refinement(base.correction, info)
        if not all(bool(torch.isfinite(value).all()) for value in static + predicted + transported):
            raise RuntimeError('Nonfinite transported anchor')

        if self.method == 'g02_component_axis':
            innovations = []
            for name, current, anchor_u, anchor_t in zip(
                    ('low', 'residual'), components, static, transported):
                axis = _filtered_component(current-anchor_u, prediction,
                                           self.guide_scale, high_frequency_weight)
                trans = _filtered_component(current-anchor_t, prediction,
                                            self.guide_scale, high_frequency_weight)
                _, _, _, _, innovation, valid, _, _, _ = _pair_geometry(axis, trans, prediction)
                innovations.append(innovation)
                info.update({
                    f'guidance_{name}_axis_RMS': _rms(axis),
                    f'guidance_{name}_innovation_RMS': _rms(innovation),
                    f'guidance_{name}_valid_fraction': float(valid.float().mean()),
                })
            dtype = innovations[0].dtype
            proposal = base.correction.to(dtype) + innovations[0] + innovations[1]
            info['guidance_innovation_RMS'] = _rms(innovations[0] + innovations[1])
        else:
            trans = correction_from_anchor(prediction, transported[0]+transported[1],
                                           self.guide_scale, high_frequency_weight)
            a, t, d, unit, innovation, valid, na, nt, nd = _pair_geometry(
                base.correction, trans, prediction)
            info.update(guidance_axis_RMS=_rms(a), guidance_transport_RMS=_rms(t),
                        guidance_pair_valid_fraction=float(valid.float().mean()),
                        guidance_fallback_fraction=float((~valid).float().mean()))
            safe_a = torch.where(valid, na, torch.ones_like(na))
            safe_t = torch.where(valid, nt, torch.ones_like(nt))
            cosine = _dot(a / safe_a, t / safe_t)
            info['guidance_pair_cosine_sum_per_sample'] = float(cosine[valid].sum()) / len(prediction)
            info['guidance_transport_over_axis_norm_sum_per_sample'] = float((nt/safe_a)[valid].sum()) / len(prediction)

            if self.method == 'g03_tangent_innovation':
                secondary = d - _dot(d, unit)*unit
                secondary_norm = _norm(secondary)
                # Nearly dependent raw/axis directions add no second constraint.
                valid_secondary = valid & (secondary_norm > torch.finfo(prediction.dtype).eps*nd)
                secondary_unit = secondary / torch.where(
                    valid_secondary, secondary_norm, torch.ones_like(secondary_norm))
                removed = _dot(innovation, secondary_unit)*secondary_unit
                removed = torch.where(valid_secondary, removed, torch.zeros_like(removed))
                innovation = innovation - removed
                info.update(guidance_second_axis_valid_fraction=float(valid_secondary.float().mean()),
                            guidance_removed_radial_innovation_RMS=_rms(removed))
            elif self.method == 'g04_norm_envelope':
                radius = torch.maximum(na, nt)
                allowance2 = (radius.square()-na.square()).clamp_min(0.)
                innovation2 = _dot(innovation, innovation)
                usable = valid & (innovation2 > 0.)
                factor = (allowance2 / torch.where(
                    usable, innovation2, torch.ones_like(innovation2))).sqrt().clamp(max=1.)
                factor = torch.where(usable, factor, torch.zeros_like(factor))
                innovation = factor*innovation
                info.update(guidance_envelope_factor_mean=float(factor.mean()),
                            guidance_envelope_zero_fraction=float((factor == 0.).float().mean()),
                            guidance_envelope_radius_RMS=_rms(radius))
            proposal = a + innovation
            info['guidance_innovation_RMS'] = _rms(innovation)
        rounded = (prediction + proposal.to(prediction.dtype)) - prediction
        if not bool(torch.isfinite(rounded).all()):
            raise RuntimeError('Nonfinite guidance4 correction')
        info['guidance_output_RMS'] = _rms(rounded)
        return Refinement(rounded, info)
