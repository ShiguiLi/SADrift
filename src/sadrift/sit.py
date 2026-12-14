# SPDX-License-Identifier: MIT
"""Public SiT facade; all numerical operations stay in the frozen backend."""
from dataclasses import dataclass
import math
import torch
from ._sit_backend.algorithm import ps_sampling
from ._sit_backend.algorithm.ps_registry import PS01, PS02

PS_COORDINATE = (
    "Raw joint/branch data-coordinate windows inside raw-velocity EMA moment-matched "
    "Heun predictor/corrector with optional calibrated local OU"
)


@dataclass
class SiTOutput:
    latents: torch.Tensor
    method: str
    nodes: int
    paired_cfg_nfe: int
    gaussian_draws: int
    algorithm_stream_seed: object
    intervals: list
    prediction_coordinate: str


@torch.no_grad()
def sample(model, latents, labels, *, nodes=20, cfg_scale=1.5,
           seed=2, batch_index=0, beta=.9, kappa=1., strength=.75,
           use_ou=False, chunk_size=None, grid=None, trace=None):
    """Sample one batch of [B,4,H,W] SiT latents, using two CFG stages/interval.

    The caller owns input noise and labels. Optional OU owns a private Gaussian
    stream. Each call creates fresh history; no model forward is added here.
    strength=0 routes through the frozen raw-Heun bypass.
    The reported 50k measurements use 5/20 uniform nodes.
    """
    if not isinstance(nodes, int) or nodes < 2:
        raise ValueError("nodes must be an integer >=2")
    if latents.ndim != 4 or latents.shape[1] != 4 or latents.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected float32/float64 SiT latents [B,4,H,W]")
    if labels.shape != (len(latents),) or labels.device != latents.device or labels.dtype != torch.long:
        raise ValueError("Expected torch.long class labels [B] on the latent device")
    if not bool(((labels >= 0) & (labels < 1000)).all()):
        raise ValueError("ImageNet class labels must lie in [0,999]")
    if not all(math.isfinite(v) for v in (cfg_scale, strength)) or cfg_scale < 0 or not 0 <= strength < 1:
        raise ValueError("Finite CFG>=0 and 0<=strength<1 required")
    recipe = PS02 if use_ou else PS01
    sampler = ps_sampling.RecipeSampler(model, recipe, seed=seed, batch=batch_index,
        beta=beta, kappa=kappa, strength=strength, use_ou=use_ou, chunk_size=chunk_size)
    result, calls = ps_sampling.integrate(sampler, latents, labels, nodes,
        cfg_scale=cfg_scale, grid=grid, trace=trace)
    coordinate = PS_COORDINATE
    draws = sampler.ou.draws if sampler.ou is not None else 0
    method = 'SADrift+OU' if use_ou else 'SADrift'
    records = [dict(row, method=method) for row in sampler.records]
    return SiTOutput(result, method, nodes, calls, draws, sampler.stream_seed,
                     records, coordinate)


class SiTSampler:
    """Reusable configuration; each sample call creates a fresh frozen sampler."""
    def __init__(self, **options):
        self.options = dict(options)

    def sample(self, model, latents, labels, **options):
        return sample(model, latents, labels, **(self.options | options))


SADrift = SiTSampler

