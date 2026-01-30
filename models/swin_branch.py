"""
Swin Transformer Branch for Feature Extraction

This module implements the Transformer branch using Swin Transformer as the backbone.
The classification head is removed to extract features.
"""

import torch
import torch.nn as nn
import timm


class SwinBranch(nn.Module):
    """
    Swin Transformer feature extractor branch.

    Uses pretrained Swin Transformer Tiny from timm library and removes the
    classification head to extract 768-dimensional features.

    Args:
        pretrained (bool): Whether to use ImageNet pretrained weights. Default: True
        freeze_backbone (bool): Whether to freeze backbone parameters. Default: False
        model_name (str): Swin model variant. Default: 'swin_tiny_patch4_window7_224'

    Input:
        x: Tensor of shape [B, 3, 224, 224]

    Output:
        features: Tensor of shape [B, 768]
    """

    def __init__(self, pretrained=True, freeze_backbone=False,
                 model_name='swin_tiny_patch4_window7_224'):
        super(SwinBranch, self).__init__()

        # Load pretrained Swin Transformer from timm
        self.swin = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head, return features only
        )

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.swin.parameters():
                param.requires_grad = False

        # Output dimension is 768 for Swin Tiny
        self.output_dim = 768

    def forward(self, x):
        """
        Forward pass through Swin Transformer feature extractor.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            features: Feature tensor of shape [B, 768]
        """
        # Extract features
        # timm models with num_classes=0 return features directly
        features = self.swin(x)  # [B, 768]

        return features

    def unfreeze(self):
        """Unfreeze all parameters in the backbone."""
        for param in self.swin.parameters():
            param.requires_grad = True

    def freeze(self):
        """Freeze all parameters in the backbone."""
        for param in self.swin.parameters():
            param.requires_grad = False


if __name__ == "__main__":
    # Test the Swin branch
    print("Testing Swin Transformer Branch...")

    # Create model
    model = SwinBranch(pretrained=False)  # Use False for faster testing

    # Create dummy input
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)

    # Forward pass
    output = model(dummy_input)

    # Check output shape
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: [{batch_size}, 768]")

    assert output.shape == (batch_size, 768), "Output shape mismatch!"
    print("✓ Swin Transformer Branch test passed!")
