"""
Dataset and DataLoader for Egg Classification

This module provides:
- EggDataset: Custom dataset class for loading egg images
- get_transforms: Function to get data augmentation transforms
- get_data_loaders: Factory function to create train/val/test data loaders
"""

import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class EggDataset(Dataset):
    """
    Custom Dataset for Egg Classification.

    Loads images from a directory structure:
        root/
            ├── Damaged/
            │   ├── img1.jpg
            │   └── ...
            └── Not Damaged/
                ├── img1.jpg
                └── ...

    Args:
        root_dir (str): Root directory containing class folders
        transform (callable, optional): Transform to apply to images
        class_to_idx (dict, optional): Mapping from class names to indices

    Returns:
        image: Transformed image tensor
        label: Class label (0 or 1)
    """

    def __init__(self, root_dir, transform=None, class_to_idx=None):
        self.root_dir = root_dir
        self.transform = transform

        # Define class mapping
        if class_to_idx is None:
            self.class_to_idx = {
                'Damaged': 0,
                'Not Damaged': 1
            }
        else:
            self.class_to_idx = class_to_idx

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        # Load image paths and labels
        self.samples = []
        self._load_samples()

    def _load_samples(self):
        """Load all image paths and their labels."""
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)

            if not os.path.exists(class_dir):
                print(f"Warning: Class directory not found: {class_dir}")
                continue

            # Get all image files
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    img_path = os.path.join(class_dir, img_name)
                    self.samples.append((img_path, class_idx))

        print(f"Loaded {len(self.samples)} images from {self.root_dir}")

        # Print class distribution
        class_counts = {}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        for class_name, count in class_counts.items():
            print(f"  {class_name}: {count} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """
        Get a sample from the dataset.

        Args:
            idx (int): Index of the sample

        Returns:
            image: Transformed image tensor [3, 224, 224]
            label: Class label (0 or 1)
        """
        img_path, label = self.samples[idx]

        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image if loading fails
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        # Apply transforms
        if self.transform:
            image = self.transform(image)

        return image, label

    def get_class_weights(self):
        """
        Calculate class weights for handling imbalanced datasets.

        Returns:
            weights: Tensor of class weights [num_classes]
        """
        class_counts = [0] * len(self.class_to_idx)
        for _, label in self.samples:
            class_counts[label] += 1

        total = sum(class_counts)
        weights = [total / (len(class_counts) * count) for count in class_counts]

        return torch.FloatTensor(weights)


def get_transforms(split='train', image_size=224):
    """
    Get data augmentation transforms for different splits.

    Args:
        split (str): One of 'train', 'val', or 'test'
        image_size (int): Target image size. Default: 224

    Returns:
        transform: Composed transforms
    """
    # ImageNet normalization
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    if split == 'train':
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomRotation(degrees=30),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.ToTensor(),
            normalize
        ])
    else:
        # Validation/Test transforms without augmentation
        transform = transforms.Compose([
            transforms.Resize(int(image_size * 1.14)),  # 256 for 224
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize
        ])

    return transform


def get_data_loaders(data_root, batch_size=16, num_workers=4, pin_memory=True):
    """
    Create data loaders for train, validation, and test sets.

    Args:
        data_root (str): Root directory containing train/val/test folders
        batch_size (int): Batch size for data loaders. Default: 16
        num_workers (int): Number of worker processes. Default: 4
        pin_memory (bool): Whether to pin memory for faster GPU transfer. Default: True

    Returns:
        dict: Dictionary containing 'train', 'val', and 'test' data loaders

    Example:
        >>> loaders = get_data_loaders('dataset', batch_size=16)
        >>> train_loader = loaders['train']
        >>> for images, labels in train_loader:
        >>>     # Training code here
        >>>     pass
    """
    # Define paths
    train_dir = os.path.join(data_root, 'train')
    val_dir = os.path.join(data_root, 'val')
    test_dir = os.path.join(data_root, 'test')

    # Check if directories exist
    for split, path in [('train', train_dir), ('val', val_dir), ('test', test_dir)]:
        if not os.path.exists(path):
            raise ValueError(f"{split} directory not found: {path}")

    # Get transforms
    train_transform = get_transforms('train')
    val_transform = get_transforms('val')
    test_transform = get_transforms('test')

    # Create datasets
    print("\nCreating datasets...")
    train_dataset = EggDataset(train_dir, transform=train_transform)
    val_dataset = EggDataset(val_dir, transform=val_transform)
    test_dataset = EggDataset(test_dir, transform=test_transform)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True  # Drop last incomplete batch for stable training
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )

    print(f"\nData loaders created:")
    print(f"  Train: {len(train_dataset)} images, {len(train_loader)} batches")
    print(f"  Val: {len(val_dataset)} images, {len(val_loader)} batches")
    print(f"  Test: {len(test_dataset)} images, {len(test_loader)} batches")

    # Calculate and print class weights
    class_weights = train_dataset.get_class_weights()
    print(f"\nClass weights (for handling imbalance):")
    for class_name, weight in zip(train_dataset.idx_to_class.values(), class_weights):
        print(f"  {class_name}: {weight:.4f}")

    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader,
        'class_weights': class_weights,
        'class_to_idx': train_dataset.class_to_idx,
        'idx_to_class': train_dataset.idx_to_class
    }


if __name__ == "__main__":
    # Test the dataset and data loaders
    print("Testing EggDataset and DataLoaders...")

    # Test with a dummy directory structure
    # In practice, you would use your actual dataset path
    data_root = "dataset"

    if os.path.exists(data_root):
        try:
            loaders = get_data_loaders(data_root, batch_size=8, num_workers=0)

            # Test train loader
            print("\nTesting train loader...")
            train_loader = loaders['train']
            images, labels = next(iter(train_loader))
            print(f"Batch shape: {images.shape}")
            print(f"Labels shape: {labels.shape}")
            print(f"Labels: {labels}")

            print("\n✓ Dataset and DataLoader test passed!")
        except Exception as e:
            print(f"Error: {e}")
            print("Make sure the dataset directory exists with train/val/test folders")
    else:
        print(f"Dataset directory not found: {data_root}")
        print("Please run balance_and_split_dataset.py first to create the dataset")
