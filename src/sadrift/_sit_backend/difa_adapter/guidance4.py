# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""SiT parameterization and Euler/Heun accepted-observation lifecycle.

The four core algorithms and log-SNR memory observer do not know the solver.
This adapter keeps the established Heun interval-frozen raw-history protocol.
Other solvers need their own acceptance/rollback and prediction conversion.
"""
import math

import torch

from sadrift._sit_backend.difa import PredictionRecord
from sadrift._sit_backend.difa.guidance4 import METHODS, GuidanceDiFA, LogSNRMemory
from sadrift._sit_backend.difa.unified import standardize_components
from .sit import SiTDiFA, _cfg_output, _log_snr, _merge_stats


def _rms(value):
    return float(value.square().mean().sqrt())


def _cosine(left, right):
    norm = left.square().sum().sqrt()*right.square().sum().sqrt()
    return float((left*right).sum()/norm) if float(norm) > 0. else None


class GuidanceSiTDiFA(SiTDiFA):
    def __init__(self, model, method, guide_scale=1.75, window_size=3,
                 chunk_size=None, *, solver='heun'):
        if method not in METHODS:
            raise ValueError('Unknown guidance4 candidate: ' + str(method))
        self.method = method
        super().__init__(model, guide_scale, window_size, chunk_size, solver=solver)
        self.algorithm = GuidanceDiFA(method, guide_scale, model.patch_size)

    def reset(self):
        super().reset()
        self.memory_state = LogSNRMemory()
        self.memory_last_time = None

    def _standardized(self, data):
        pieces = [standardize_components(data[lo:lo+self.chunk])
                  for lo in range(0, len(data), self.chunk)]
        return tuple(torch.cat([item[index] for item in pieces], 0) for index in (0, 1))

    def _commit(self, records, observations):
        if self.method == 'g01_memory_axis':
            before = self.memory_state.snapshot()
            try:
                for record, shapes in zip(records, observations):
                    self.memory_state.commit(record.log_snr, shapes)
            except Exception:
                self.memory_state.restore(before)
                raise
            self.memory_last_time = records[-1].time
        self.reference.commit(*records)
        self.stats['raw_commits'] = self.reference.commits

    @torch.no_grad()
    def __call__(self, x, t, y, cfg_scale=1.5):
        scalar = self._validate(t, y)
        start = self.pending is None
        n = len(x)//2
        remaining = 1.-scalar
        raw = self.model(torch.cat([x[:n], x[:n]], 0), t, y)
        prediction = _cfg_output(raw, cfg_scale)
        data = x[:n] + remaining*prediction[:n]
        ell = _log_snr(scalar)
        record = self.reference.record(data, ell, scalar)
        memory_mode = self.method == 'g01_memory_axis'
        shapes = self._standardized(data) if memory_mode else None
        snapshot = self.reference.snapshot() if start else self.pending['snapshot']
        memory_snapshot = self.memory_state.snapshot() if start else self.pending['memory_snapshot']
        memory, mass = memory_snapshot[:2] if memory_mode else (None, 0.)
        available = bool(snapshot) or (memory_mode and memory is not None and mass > 0.)
        endpoint = scalar == 1.
        gate = 0. if endpoint else 1.-1./(1.+math.exp(-ell))
        info = {}
        if endpoint or self.scale <= 1. or not available:
            result = prediction
        else:
            pieces, rows = [], []
            for lo in range(0, n, self.chunk):
                hi = min(n, lo+self.chunk)
                history = [PredictionRecord(value[lo:hi], level, time)
                           for value, level, time in snapshot]
                chunk_memory = tuple(value[lo:hi] for value in memory) if memory is not None else None
                refined = self.algorithm.refine(
                    data[lo:hi], history, log_snr=ell, high_frequency_weight=gate,
                    memory=chunk_memory, mass=mass)
                pieces.append(refined.correction)
                rows.append((hi-lo, refined.diagnostics))
            increment = torch.cat(pieces, 0)
            info = _merge_stats(rows)
            valid_fraction = info.get('guidance_pair_valid_fraction', 0.)
            if valid_fraction > 0.:
                for prefix in ('guidance_pair_cosine', 'guidance_transport_over_axis_norm'):
                    if prefix+'_sum_per_sample' in info:
                        info[prefix+'_mean'] = info[prefix+'_sum_per_sample']/valid_fraction
            result = torch.cat([prediction[:n]+increment, prediction[n:]], 0)
        if not bool(torch.isfinite(result).all()):
            raise RuntimeError('Nonfinite guidance4 output; raw history was not committed')
        delta = result[:n]-prediction[:n]
        trace = dict(t=scalar,
                     stage='euler' if self.solver == 'euler' else (
                         'accepted_start' if start else 'provisional_endpoint'),
                     method=self.method, data_log_snr=ell, data_gain=remaining,
                     high_frequency_gate=gate, endpoint_bypass=endpoint,
                     read_history_times=[entry[2] for entry in snapshot],
                     read_history_count=len(snapshot),
                     applied_velocity_correction_RMS=_rms(delta),
                     applied_data_correction_RMS=_rms(remaining*delta))
        trace.update(info)
        if memory_mode:
            trace.update(memory_mass_read=mass, memory_intervals_read=memory_snapshot[4],
                         memory_raw_observations_read=memory_snapshot[5],
                         memory_last_time_read=self.memory_last_time,
                         memory_logsnr_scale=1.)
        self.stats['calls'] += 1
        if self.condition is None:
            self.condition = y.detach().clone()
        if self.solver == 'euler':
            self._commit((record,), (shapes,))
            self.stats['intervals'] += 1
            self.last_end = scalar
        elif start:
            self.pending = dict(t=scalar, record=record, snapshot=snapshot,
                                memory_snapshot=memory_snapshot, shapes=shapes,
                                velocity=prediction[:n].detach().clone(), delta=delta.detach())
        else:
            step = scalar-self.pending['t']
            dv = (step/2.)*(prediction[:n]-self.pending['velocity'])
            db = (step/2.)*(delta-self.pending['delta'])
            trace.update(interval_dt=step, heun_euler_raw_RMS=_rms(dv),
                         heun_euler_guidance_RMS=_rms(db), heun_euler_total_RMS=_rms(dv+db),
                         heun_euler_raw_guidance_global_cosine=_cosine(dv, db),
                         guidance_stage_global_cosine=_cosine(self.pending['delta'], delta))
            self._commit((self.pending['record'], record), (self.pending['shapes'], shapes))
            self.stats['intervals'] += 1
            self.last_end = scalar
            self.pending = None
        if memory_mode:
            trace.update(memory_mass_after=self.memory_state.mass,
                         memory_intervals_after=self.memory_state.intervals)
        self.stats['trace'].append(trace)
        return result
