"""Explicit entry point for the verified SiT Heun-stage backend."""
from .sit import SiTSampler, SiTOutput, sample
from ._sit_backend.algorithm.ps_core import EMAStage, CalibratedOU
from ._sit_backend.algorithm.stage_drift import DriftStep, VelocityObservation

__all__ = ["SiTSampler", "SiTOutput", "sample", "EMAStage", "CalibratedOU",
           "DriftStep", "VelocityObservation"]

