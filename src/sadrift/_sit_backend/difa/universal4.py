# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""Four data-prediction refinements independent of integration stages.

Only raw data tensors and their log-SNR levels enter the construction.  The
third field of a historical PredictionRecord is deliberately ignored: current
and historical progress are both derived from log-SNR.  The caller owns
history commits, rollback, parameterization conversion and singular endpoints.

These are geometric hypotheses, not denoising-error or confidence estimators.
"""
import math

import torch
import torch.nn.functional as F

from .core import DiFA, Refinement, _to_groups, _from_groups
from .unified import UnifiedDiFA, _aligned_values, binomial_filter


METHODS = (
    'q01_norm_floor',
    'q02_parallel_preserve',
    'q03_anchor_realign',
    'q04_innovation_budget',
)


def progress_from_log_snr(log_snr):
    """rho=alpha/(alpha+sigma) for positive scales, using ell=log(alpha²/sigma²)."""
    level = 0.5 * float(log_snr)
    if not math.isfinite(level):
        raise ValueError('log_snr must be finite')
    if level >= 0.:
        return 1. / (1. + math.exp(-level))
    value = math.exp(level)
    return value / (1. + value)


def radial_residual(value, prediction):
    """Parent U01 per-image CHW projection, including its 1e-8 denominator."""
    dims = tuple(range(1, prediction.ndim))
    coefficient = (value * prediction).sum(dims, keepdim=True) / (
        prediction.square().sum(dims, keepdim=True) + 1e-8)
    return value - coefficient * prediction


def correction_from_anchor(prediction, anchor, guide_scale, high_frequency_weight):
    residual = radial_residual(prediction - anchor, prediction)
    low = binomial_filter(residual)
    correction = (guide_scale - 1.) * (
        low + high_frequency_weight * (residual - low))
    return (prediction + correction) - prediction


def _rms(value):
    dtype = torch.float64 if value.dtype == torch.float64 else torch.float32
    return float(value.to(dtype).square().mean().sqrt())


def _norm(value):
    return torch.linalg.vector_norm(value, dim=(1, 2, 3), keepdim=True)


def _last_secant(aligned, coordinates):
    """Average duplicate progress observations only for the local secant."""
    groups = []
    for index, coordinate in enumerate(coordinates):
        found = next((group for group in groups
                      if abs(group[0] - coordinate) <= 2e-7), None)
        if found is None:
            groups.append([coordinate, [index]])
        else:
            found[1].append(index)
    groups.sort(key=lambda group: group[0])
    if len(groups) < 2:
        return None, None, None, None, len(groups)
    left_coordinate, left_indices = groups[-2]
    right_coordinate, right_indices = groups[-1]
    gap = right_coordinate - left_coordinate
    if gap <= 1e-8:
        return None, None, None, None, len(groups)
    left = aligned[:, left_indices].mean(1)
    right = aligned[:, right_indices].mean(1)
    return (right - left) / gap, right, right_coordinate, gap, len(groups)


def build_anchors(prediction, history, *, log_snr, group_size):
    """Construct static, extrapolated and transported component anchors.

    The U01/T01 spatial arithmetic is retained.  Unlike the historical T01
    adapter, no raw time label is read; every coordinate is sigmoid(ell/2).
    This helper assumes inputs have already been validated by refine().
    """
    old = torch.stack([record[0] for record in history], 1)
    logits = prediction.new_tensor([-abs(log_snr - record[1]) for record in history])
    weights = logits.softmax(0)[None].expand(len(prediction), -1)
    current_low = F.avg_pool2d(prediction, 5, 1, 2)
    components = (current_low, prediction - current_low)
    batch, count, channels, height, width = old.shape
    old_low = F.avg_pool2d(old.reshape(batch * count, channels, height, width),
                         5, 1, 2).reshape_as(old)
    aligned = [
        _aligned_values(components[0], old_low),
        _aligned_values(components[1], old - old_low),
    ]
    coordinates = [progress_from_log_snr(record[1]) for record in history]
    rho = progress_from_log_snr(log_snr)
    static, predicted, transported = [], [], []
    eta = 0.
    unique_count = 0
    for values, _ in aligned:
        grouped = _to_groups(values, group_size)
        anchor = _from_groups(
            (weights[:, :, None, None] * grouped).sum(1), height, width, group_size)
        slope, latest, last_rho, gap, unique_count = _last_secant(values, coordinates)
        static.append(anchor)
        if slope is None or rho <= last_rho:
            predicted.append(anchor)
            transported.append(anchor)
        else:
            advance = rho - last_rho
            extrapolated = latest + advance * slope
            eta = min(.5, advance / (advance + gap + 1e-8))
            predicted.append(extrapolated)
            transported.append((1. - eta) * anchor + eta * extrapolated)
    diagnostics = dict(
        universal_progress=rho,
        universal_unique_progress_count=unique_count,
        universal_transport_eta=eta,
        universal_transport_active=float(eta > 0.),
        low_alignment_degenerate_fraction=aligned[0][1],
        residual_alignment_degenerate_fraction=aligned[1][1],
        latest_weight_mean=float(weights[:, -1].mean()),
    )
    return components, static, predicted, transported, eta, diagnostics


def _realign_component(anchor, current):
    current_mean = current.mean((-2, -1), keepdim=True)
    current_std = (current - current_mean).square().mean((-2, -1), keepdim=True).sqrt()
    anchor_mean = anchor.mean((-2, -1), keepdim=True)
    anchor_std = (anchor - anchor_mean).square().mean((-2, -1), keepdim=True).sqrt()
    result = current_mean + (anchor - anchor_mean) * current_std / anchor_std.clamp_min(1e-6)
    return result, float((anchor_std < 1e-6).float().mean())


class UniversalDiFA(DiFA):
    """Independent geometric modifications of U01 and transported consensus.

    Q01 protects total guidance norm; Q02 protects its projection onto the
    U01 axis; Q03 realigns transported component anchors; Q04 budgets anchor
    displacement relative to static innovation.  None receives an integration
    method, a stage, a node count, or an integration step size.
    """

    def __init__(self, method, guide_scale=1.75, group_size=2):
        if method not in METHODS:
            raise ValueError('Unknown universal candidate: ' + str(method))
        super().__init__(guide_scale, group_size)
        self.method = method
        self.baseline = UnifiedDiFA('band_binomial', guide_scale, group_size)

    @torch.no_grad()
    def refine(self, prediction, history=(), *, log_snr, high_frequency_weight,
               memory=None, mass=0.):
        if memory is not None or mass != 0.:
            raise ValueError('Universal4 candidates use raw history only')
        if prediction.ndim != 4 or not prediction.is_floating_point():
            raise ValueError('Expected floating prediction[B,C,H,W]')
        if min(prediction.shape) < 1:
            raise ValueError('Prediction dimensions must be nonempty')
        height, width = prediction.shape[-2:]
        if height % self.group_size or width % self.group_size:
            raise ValueError('Spatial shape must be divisible by group_size')
        if not math.isfinite(log_snr) or not 0. <= high_frequency_weight <= 1.:
            raise ValueError('Invalid schedule values')
        if not bool(torch.isfinite(prediction).all()):
            raise ValueError('Prediction must be finite')
        for record in history:
            value, level = record[0], record[1]
            if (value.shape, value.dtype, value.device) != (
                    prediction.shape, prediction.dtype, prediction.device):
                raise ValueError('History must match prediction shape, dtype and device')
            if not math.isfinite(level) or not bool(torch.isfinite(value).all()):
                raise ValueError('Historical prediction/log-SNR must be finite')
        base = self.baseline.refine(prediction, history, log_snr=log_snr,
                                    high_frequency_weight=high_frequency_weight)
        info = dict(base.diagnostics)
        info.update(history_count=len(history), universal_transport_active=0.,
                    universal_pair_valid_fraction=0., universal_fallback_fraction=0.)
        if not history or self.guide_scale <= 1.:
            return Refinement(base.correction, info)

        components, static, predicted, transported, eta, extra = build_anchors(
            prediction, history, log_snr=log_snr, group_size=self.group_size)
        info.update(extra)
        if eta == 0.:
            # Exact inactive U01, including its combined-component reduction.
            return Refinement(base.correction, info)
        all_anchors = static + predicted + transported
        if not all(bool(torch.isfinite(value).all()) for value in all_anchors):
            raise RuntimeError('Nonfinite transported anchor')
        static_anchor = static[0] + static[1]
        transported_anchor = transported[0] + transported[1]
        info.update(universal_static_anchor_RMS=_rms(static_anchor),
                    universal_transported_anchor_RMS=_rms(transported_anchor))

        if self.method in {'q01_norm_floor', 'q02_parallel_preserve'}:
            transport_correction = correction_from_anchor(
                prediction, transported_anchor, self.guide_scale, high_frequency_weight)
            dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
            b_u, b_t, raw = (value.to(dtype) for value in
                             (base.correction, transport_correction, prediction))
            n_u, n_t, n_raw = _norm(b_u), _norm(b_t), _norm(raw)
            if not all(bool(torch.isfinite(value).all()) for value in (b_u, b_t, n_u, n_t, n_raw)):
                raise RuntimeError('Nonfinite paired guidance')
            threshold = torch.finfo(prediction.dtype).eps * n_raw
            valid = (n_u > threshold) & (n_t > threshold) & (n_u > 0.) & (n_t > 0.)
            safe_u = torch.where(valid, n_u, torch.ones_like(n_u))
            safe_t = torch.where(valid, n_t, torch.ones_like(n_t))
            unit_u, unit_t = b_u / safe_u, b_t / safe_t
            if self.method == 'q01_norm_floor':
                proposal = torch.maximum(n_u, n_t) * unit_t
            else:
                parallel = (b_t * unit_u).sum((1, 2, 3), keepdim=True)
                proposal = b_u + b_t - parallel * unit_u
            proposal = proposal.to(prediction.dtype)
            rounded = (prediction + proposal) - prediction
            correction = torch.where(valid, rounded, base.correction)
            info.update(universal_pair_valid_fraction=float(valid.float().mean()),
                        universal_fallback_fraction=float((~valid).float().mean()),
                        universal_U01_guidance_RMS=_rms(b_u),
                        universal_transport_guidance_RMS=_rms(b_t))
            cosine = (unit_u * unit_t).sum((1, 2, 3), keepdim=True)
            ratio = n_t / safe_u
            # Aggregators can reconstruct valid-only means across unequal
            # chunks: sum_per_sample / universal_pair_valid_fraction.
            info['universal_pair_cosine_sum_per_sample'] = float(cosine[valid].sum()) / len(prediction)
            info['universal_transport_over_U01_norm_sum_per_sample'] = float(ratio[valid].sum()) / len(prediction)
            if bool(valid.any()):
                info['universal_pair_cosine_mean'] = float(cosine[valid].mean())
                info['universal_transport_over_U01_norm_mean'] = float(ratio[valid].mean())
        elif self.method == 'q03_anchor_realign':
            realigned = [_realign_component(anchor, component)
                         for anchor, component in zip(transported, components)]
            anchor = realigned[0][0] + realigned[1][0]
            correction = correction_from_anchor(
                prediction, anchor, self.guide_scale, high_frequency_weight)
            info.update(universal_realign_low_degenerate_fraction=realigned[0][1],
                        universal_realign_residual_degenerate_fraction=realigned[1][1],
                        universal_realigned_anchor_RMS=_rms(anchor))
        else:
            predicted_anchor = predicted[0] + predicted[1]
            dtype = torch.float64 if prediction.dtype == torch.float64 else torch.float32
            raw = prediction.to(dtype)
            r = radial_residual(raw - static_anchor.to(dtype), raw)
            displacement = predicted_anchor.to(dtype) - static_anchor.to(dtype)
            d = radial_residual(displacement, raw)
            r2 = r.square().sum((1, 2, 3), keepdim=True)
            d2 = d.square().sum((1, 2, 3), keepdim=True)
            budget = r2 / (r2 + d2 + 1e-8)
            anchor = (static_anchor.to(dtype) + eta * budget * displacement).to(prediction.dtype)
            correction = correction_from_anchor(
                prediction, anchor, self.guide_scale, high_frequency_weight)
            info.update(universal_innovation_budget_mean=float(budget.mean()),
                        universal_innovation_budget_min=float(budget.min()),
                        universal_innovation_budget_max=float(budget.max()),
                        universal_effective_eta_mean=float((eta * budget).mean()),
                        universal_static_innovation_RMS=_rms(r),
                        universal_predicted_displacement_RMS=_rms(d))
        if not bool(torch.isfinite(correction).all()):
            raise RuntimeError('Nonfinite universal candidate correction')
        return Refinement(correction, info)
