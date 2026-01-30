"""
Distillation package for Knowledge Distillation

This package contains:
- Distillation losses (KD loss, feature loss, etc.)
- Distillation trainer
"""

from .losses import DistillationLoss, KDLoss, FeatureDistillationLoss
from .distiller import Distiller

__all__ = [
    'DistillationLoss',
    'KDLoss',
    'FeatureDistillationLoss',
    'Distiller'
]
