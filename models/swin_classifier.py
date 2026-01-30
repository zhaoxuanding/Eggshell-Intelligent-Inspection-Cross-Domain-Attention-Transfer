"""
Swin Transformer Classifier

Complete Swin Transformer model with classification head for egg classification.
"""

import torch
import torch.nn as nn
from .swin_branch import SwinBranch


class SwinClassifier(nn.Module):
    """
    Swin Transformer classifier for binary classification.

    Architecture:
        Input Image [B, 3, 224, 224]
            ↓
        Swin Transformer → [B, 768]
            ↓
        Classification Head → [B, num_classes]

    Args:
        num_classes (int): Number of output classes. Default: 2
        pretrained (bool): Whether to use pretrained backbone. Default: True
        dropout_rate (float): Dropout rate in classification head. Default: 0.3
        model_name (str): Swin model variant. Default: 'swin_tiny_patch4_window7_224'
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.3,
                 model_name='swin_tiny_patch4_window7_224'):
        super(SwinClassifier, self).__init__()

        self.num_classes = num_classes

        # Swin backbone
        self.backbone = SwinBranch(
            pretrained=pretrained,
            freeze_backbone=False,
            model_name=model_name
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(768, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(256, num_classes)
        )

        # Initialize classifier weights
        self._init_classifier_weights()

    def _init_classifier_weights(self):
        """Initialize weights for the classification head."""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            logits: Output logits of shape [B, num_classes]
        """
        # Extract features
        features = self.backbone(x)  # [B, 768]

        # Classification
        logits = self.classifier(features)  # [B, num_classes]

        return logits

    def get_features(self, x):
        """
        Extract features without classification.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            features: Feature tensor of shape [B, 768]
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze the Swin backbone."""
        self.backbone.freeze()

    def unfreeze_backbone(self):
        """Unfreeze the Swin backbone."""
        self.backbone.unfreeze()


if __name__ == "__main__":
    # Test the Swin Classifier
    print("Testing Swin Classifier...")

    # Create model
    model = SwinClassifier(num_classes=2, pretrained=False)

    # Print model summary
    print(f"\nModel Summary:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Create dummy input
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)

    # Forward pass
    output = model(dummy_input)

    # Check output shape
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: [{batch_size}, 2]")

    assert output.shape == (batch_size, 2), "Output shape mismatch!"

    # Test feature extraction
    features = model.get_features(dummy_input)
    print(f"Feature shape: {features.shape}")
    assert features.shape == (batch_size, 768), "Feature shape mismatch!"

    print("\n✓ Swin Classifier test passed!")
