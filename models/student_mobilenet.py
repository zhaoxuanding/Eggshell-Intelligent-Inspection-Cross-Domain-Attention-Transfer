"""
MobileNetV3 Student Model

轻量级学生模型，用于从Swin教师模型蒸馏知识
"""

import torch
import torch.nn as nn
import timm


class MobileNetV3Student(nn.Module):
    """
    MobileNetV3-Large学生模型

    Architecture:
        Input Image [B, 3, 224, 224]
            ↓
        MobileNetV3-Large → [B, 1280]
            ↓
        Classification Head → [B, num_classes]

    Args:
        num_classes (int): Number of output classes. Default: 2
        pretrained (bool): Whether to use pretrained backbone. Default: True
        dropout_rate (float): Dropout rate in classification head. Default: 0.2
        width_mult (float): Width multiplier for MobileNet. Default: 1.0
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.2, width_mult=1.0):
        super(MobileNetV3Student, self).__init__()

        self.num_classes = num_classes

        # MobileNetV3-Large backbone
        # timm的mobilenetv3_large_100输出1280维特征
        self.backbone = timm.create_model(
            'mobilenetv3_large_100',
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )

        # 获取特征维度
        self.feature_dim = 1280

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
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
        features = self.backbone(x)  # [B, 1280]

        # Classification
        logits = self.classifier(features)  # [B, num_classes]

        return logits

    def get_features(self, x):
        """
        Extract features without classification.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            features: Feature tensor of shape [B, 1280]
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze the MobileNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze the MobileNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True


class EfficientNetB0Student(nn.Module):
    """
    EfficientNet-B0学生模型（备选方案）

    Architecture:
        Input Image [B, 3, 224, 224]
            ↓
        EfficientNet-B0 → [B, 1280]
            ↓
        Classification Head → [B, num_classes]

    Args:
        num_classes (int): Number of output classes. Default: 2
        pretrained (bool): Whether to use pretrained backbone. Default: True
        dropout_rate (float): Dropout rate in classification head. Default: 0.2
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.2):
        super(EfficientNetB0Student, self).__init__()

        self.num_classes = num_classes

        # EfficientNet-B0 backbone
        self.backbone = timm.create_model(
            'efficientnet_b0',
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )

        # 获取特征维度
        self.feature_dim = 1280

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(128, num_classes)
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
        features = self.backbone(x)  # [B, 1280]

        # Classification
        logits = self.classifier(features)  # [B, num_classes]

        return logits

    def get_features(self, x):
        """
        Extract features without classification.

        Args:
            x: Input tensor of shape [B, 3, 224, 224]

        Returns:
            features: Feature tensor of shape [B, 1280]
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """Freeze the EfficientNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze the EfficientNet backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True


if __name__ == "__main__":
    # Test MobileNetV3 Student
    print("Testing MobileNetV3 Student Model...")

    model = MobileNetV3Student(num_classes=2, pretrained=False)

    # Print model summary
    print(f"\nMobileNetV3 Model Summary:")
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
    assert output.shape == (batch_size, 2), "Output shape mismatch!"

    # Test feature extraction
    features = model.get_features(dummy_input)
    print(f"Feature shape: {features.shape}")
    assert features.shape == (batch_size, 1280), "Feature shape mismatch!"

    print("\n✓ MobileNetV3 Student test passed!")

    # Test EfficientNet-B0 Student
    print("\n" + "=" * 60)
    print("Testing EfficientNet-B0 Student Model...")

    model2 = EfficientNetB0Student(num_classes=2, pretrained=False)

    # Print model summary
    print(f"\nEfficientNet-B0 Model Summary:")
    total_params = sum(p.numel() for p in model2.parameters())
    trainable_params = sum(p.numel() for p in model2.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Forward pass
    output2 = model2(dummy_input)
    print(f"\nOutput shape: {output2.shape}")
    assert output2.shape == (batch_size, 2), "Output shape mismatch!"

    print("\n✓ EfficientNet-B0 Student test passed!")
