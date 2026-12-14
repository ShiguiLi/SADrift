# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""Aligned temporal references and deviation guidance in data coordinates."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F


@dataclass
class Refinement:
    """Unscaled data-derived correction and scalar diagnostics.

    The adapter determines the data-update gain and converts that update to the
    prediction representation expected by its solver.
    """

    correction: torch.Tensor
    diagnostics: dict


def _to_groups(images, group_size):
    batch, count, channels, height, width = images.shape
    image = images.reshape(batch * count, channels, height, width)
    groups = image.reshape(
        batch * count, channels, height // group_size, group_size,
        width // group_size, group_size,
    ).permute(0, 2, 4, 1, 3, 5).reshape(
        batch * count, -1, channels * group_size ** 2,
    )
    return groups.reshape(batch, count, groups.shape[1], groups.shape[2])


def _from_groups(groups, height, width, group_size):
    batch, _, dimension = groups.shape
    channels = dimension // (group_size * group_size)
    return groups.reshape(
        batch, height // group_size, width // group_size,
        channels, group_size, group_size,
    ).permute(0, 3, 1, 4, 2, 5).reshape(batch, channels, height, width)


class DiFA:
    """Model-independent refinement of spatial data predictions [B, C, H, W].

    History contains only raw data predictions. The caller provides log-SNR
    and the high-frequency residual weight, so no model time convention or
    prediction parameterization is assumed here.
    """

    def __init__(self, guide_scale=1.75, group_size=2):
        if group_size < 1:
            raise ValueError("group_size must be positive")
        if not math.isfinite(guide_scale):
            raise ValueError("guide_scale must be finite")
        self.guide_scale = guide_scale
        self.group_size = group_size

    @torch.no_grad()
    def refine(self, prediction, history, *, log_snr, high_frequency_weight):
        """Read raw history and return correction b without committing history.

        The data update is gain*b, where gain is supplied by the adapter.
        The returned correction preserves the prediction-add/subtract rounding
        of the spatial refinement. Inputs and history are not modified.
        """
        if prediction.ndim != 4 or not prediction.is_floating_point():
            raise ValueError("Expected floating prediction[B, C, H, W]")
        height, width = prediction.shape[-2:]
        if height % self.group_size or width % self.group_size:
            raise ValueError("Spatial dimensions must be divisible by group_size")
        if not math.isfinite(log_snr) or not 0. <= high_frequency_weight <= 1.:
            raise ValueError("Expected finite log_snr and a residual weight in [0, 1]")
        info = dict(history_count=len(history))
        if not history or self.guide_scale <= 1.:
            return Refinement(torch.zeros_like(prediction), info)
        for value, ell, _ in history:
            if value.shape != prediction.shape or value.dtype != prediction.dtype or value.device != prediction.device:
                raise ValueError("History must match prediction shape, dtype and device")
            if not math.isfinite(ell):
                raise ValueError("Historical log_snr must be finite")

        old = torch.stack([record[0] for record in history], 1)
        mean = prediction.mean((-2, -1), keepdim=True)
        std = (prediction - mean).square().mean((-2, -1), keepdim=True).sqrt()
        old_mean = old.mean((-2, -1), keepdim=True)
        old_std = (old - old_mean).square().mean((-2, -1), keepdim=True).sqrt()
        aligned = mean[:, None] + (old - old_mean) * std[:, None] / old_std.clamp_min(1e-6)

        logits = prediction.new_tensor([-abs(log_snr - record[1]) for record in history])
        weights = logits.softmax(0)[None].expand(len(prediction), -1)
        values = _to_groups(aligned, self.group_size)
        grouped_anchor = (weights[:, :, None, None] * values).sum(1)
        anchor = _from_groups(grouped_anchor, height, width, self.group_size)

        deviation = prediction - anchor
        dims = tuple(range(1, prediction.ndim))
        coefficient = (deviation * prediction).sum(dims, keepdim=True) / (
            prediction.square().sum(dims, keepdim=True) + 1e-8
        )
        residual = deviation - coefficient * prediction
        low = F.avg_pool2d(residual, 5, 1, 2)
        correction = (self.guide_scale - 1.) * (
            low + high_frequency_weight * (residual - low)
        )
        correction = (prediction + correction) - prediction
        info.update(
            alignment_degenerate_fraction=float((old_std < 1e-6).float().mean()),
            weight_entropy=float(-(
                weights * weights.clamp_min(torch.finfo(weights.dtype).tiny).log()
            ).sum(1).mean()),
            latest_weight_mean=float(weights[:, -1].mean()),
            high_frequency_gate=high_frequency_weight,
        )
        return Refinement(correction, info)
