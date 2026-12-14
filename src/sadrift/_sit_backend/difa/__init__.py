# SPDX-License-Identifier: MIT
# Copyright (c) 2026 ShiguiLi
"""DiFA data-prediction refinement, independent of model and solver code."""
from .core import DiFA, Refinement
from .history import PredictionHistory, PredictionRecord

__all__ = ["DiFA", "Refinement", "PredictionHistory", "PredictionRecord"]
