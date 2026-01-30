"""
Data package for Egg Classification

This package contains:
- Dataset class for loading egg images
- Data loader factory functions
- Data augmentation transforms
"""

from .dataset import EggDataset, get_data_loaders, get_transforms

__all__ = [
    'EggDataset',
    'get_data_loaders',
    'get_transforms'
]
