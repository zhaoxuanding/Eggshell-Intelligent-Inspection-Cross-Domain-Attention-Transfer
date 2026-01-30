"""
Models package for Egg Classification

This package contains:
- Swin Transformer teacher model
- MobileNetV4 student models (primary)
- MobileNetV3/EfficientNet-B0 student models (legacy)
"""

from .swin_branch import SwinBranch
from .swin_classifier import SwinClassifier
from .student_mobilenet import MobileNetV3Student, EfficientNetB0Student
from .student_mobilenetv4 import MobileNetV4Student, MobileNetV4HybridStudent

__all__ = [
    'SwinBranch',
    'SwinClassifier',
    'MobileNetV4Student',
    'MobileNetV4HybridStudent',
    'MobileNetV3Student',
    'EfficientNetB0Student'
]
