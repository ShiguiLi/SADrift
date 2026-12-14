# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""Linear-path prediction conversion and fixed-step history lifecycle for SiT."""
import math
import os

import torch

from sadrift._sit_backend.difa import DiFA, PredictionHistory, PredictionRecord


def _cfg_output(raw, scale):
    eps, rest = raw[:, :3], raw[:, 3:]
    conditional, unconditional = torch.split(eps, len(eps) // 2, dim=0)
    guided = unconditional + scale * (conditional - unconditional)
    return torch.cat([torch.cat([guided, guided], 0), rest], 1)


def _log_snr(time):
    value = max(1e-6, min(1. - 1e-6, time))
    return 2. * (math.log(value) - math.log1p(-value))


def _merge_stats(rows):
    result = {}
    for key in set().union(*(stats.keys() for _, stats in rows)):
        values = [(n, stats[key]) for n, stats in rows if stats.get(key) is not None]
        if not values:
            result[key] = None
        elif key.endswith("_min"):
            result[key] = min(value for _, value in values)
        elif key.endswith("_max"):
            result[key] = max(value for _, value in values)
        else:
            result[key] = sum(n * value for n, value in values) / sum(n for n, _ in values)
    return result


class SiTDiFA:
    """SiT model callable with DiFA refinement of final-data predictions.

    Use an eval-mode model and the original forward Euler or Heun sampler. Create a new
    wrapper for each independent batch, or reset it before reuse. The model
    receives one full paired-CFG evaluation per call; no internal hooks are used.
    """

    def __init__(self, model, guide_scale=1.75, window_size=3, chunk_size=None, *, solver="heun"):
        if model.training:
            raise ValueError("Call model.eval() before creating SiTDiFA")
        self.model = model
        if solver not in {"euler", "heun"}:
            raise ValueError("solver must be euler or heun")
        self.solver = solver
        self.scale = guide_scale
        self.chunk = max(1, int(os.environ.get("REF_CHUNK", "125"))) if chunk_size is None else max(1, int(chunk_size))
        self.algorithm = DiFA(guide_scale, model.patch_size)
        self.reference = PredictionHistory(window_size)
        self.reset()

    def reset(self):
        self.reference.reset()
        self.pending = self.last_end = self.condition = None
        self.stats = dict(calls=0, intervals=0, raw_commits=0, trace=[])

    def _validate(self, t, y):
        scalar = float(t[0])
        if not math.isfinite(scalar) or not 0. <= scalar <= 1. or not bool((t == t[0]).all()):
            raise ValueError("Expected synchronized solver times in [0, 1]")
        if self.condition is not None and not torch.equal(self.condition, y):
            raise ValueError("Condition changed without reset")
        if self.solver == "euler":
            if self.last_end is None and scalar != 0.:
                raise ValueError("This SiT adapter starts at t=0")
            if self.last_end is not None and scalar <= self.last_end:
                raise ValueError("Expected increasing Euler evaluation times")
            return scalar
        if self.pending is None:
            if self.last_end is None:
                if scalar != 0.:
                    raise ValueError("This SiT adapter starts at t=0")
            elif abs(scalar - self.last_end) > 2e-7:
                raise ValueError("Expected start evaluation at the previous endpoint time")
        elif scalar <= self.pending["t"]:
            raise ValueError("Expected provisional endpoint at a later time")
        return scalar

    @torch.no_grad()
    def __call__(self, x, t, y, cfg_scale=1.5):
        scalar = self._validate(t, y)
        remaining = 1. - scalar
        start_stage = self.pending is None
        n = len(x) // 2
        raw = self.model(torch.cat([x[:n], x[:n]], 0), t, y)
        prediction = _cfg_output(raw, cfg_scale)
        data = x[:n] + (1. - scalar) * prediction[:n]
        ell = _log_snr(scalar)
        record = self.reference.record(data, ell, scalar)
        snapshot = self.reference.snapshot() if start_stage else self.pending["snapshot"]
        endpoint = scalar == 1.
        info = {}
        if endpoint or self.scale <= 1. or not snapshot:
            result = prediction
        else:
            pieces, rows = [], []
            gate = 1. - 1. / (1. + math.exp(-ell))
            for lo in range(0, n, self.chunk):
                hi = min(n, lo + self.chunk)
                history = [PredictionRecord(value[lo:hi], level, time) for value, level, time in snapshot]
                refined = self.algorithm.refine(
                    data[lo:hi], history, log_snr=ell, high_frequency_weight=gate,
                )
                pieces.append(refined.correction)
                rows.append((hi - lo, refined.diagnostics))
            increment = torch.cat(pieces, 0)
            info = _merge_stats(rows)
            # delta_data=(1-t)*b converts back to delta_velocity=b for t<1.
            result = torch.cat([prediction[:n] + increment, prediction[n:]], 0)
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError("Nonfinite DiFA prediction; raw history not committed")

        self.stats["calls"] += 1
        if self.solver == "euler":
            self.reference.commit(record)
            self.stats["intervals"] += 1
            self.stats["raw_commits"] = self.reference.commits
            self.last_end = scalar
            if self.condition is None:
                self.condition = y.detach().clone()
        elif start_stage:
            self.pending = dict(t=scalar, record=record, snapshot=snapshot)
            if self.condition is None:
                self.condition = y.detach().clone()
        else:
            self.reference.commit(self.pending["record"], record)
            self.stats["intervals"] += 1
            self.stats["raw_commits"] = self.reference.commits
            self.last_end = scalar
            self.pending = None
        self.stats["trace"].append(dict(
            t=scalar, stage="euler" if self.solver == "euler" else (
                "accepted_start" if start_stage else "provisional_endpoint"),
            data_log_snr=ell, data_gain=remaining, endpoint_bypass=endpoint,
            read_history_times=[entry[2] for entry in snapshot],
            read_history_count=len(snapshot), **info,
        ))
        return result
