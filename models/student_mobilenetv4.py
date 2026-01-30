"""
MobileNetV4 Student Model

轻量级学生模型，用于从Swin教师模型蒸馏知识
MobileNetV4 是 Google 在 2024 年发布的最新移动端模型
"""

import torch
import torch.nn as nn
import timm


class MobileNetV4Student(nn.Module):
    """
    MobileNetV4 学生模型

    MobileNetV4 提供了多个变体：
    - mobilenetv4_conv_small: 最小模型，适合极端资源受限场景
    - mobilenetv4_conv_medium: 中等模型，平衡性能和效率
    - mobilenetv4_conv_large: 大模型，更高精度
    - mobilenetv4_hybrid_medium: 混合架构（Conv + Transformer）

    Architecture:
        Input Image [B, 3, 224, 224]
            ↓
        MobileNetV4 Backbone → [B, feature_dim]
            ↓
        Classification Head → [B, num_classes]

    Args:
        num_classes (int): 输出类别数. Default: 2
        pretrained (bool): 是否使用预训练权重. Default: True
        dropout_rate (float): 分类头的 Dropout 率. Default: 0.2
        model_variant (str): MobileNetV4 变体. Default: 'medium'
            可选: 'small', 'medium', 'large', 'hybrid_medium'
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.2,
                 model_variant='medium'):
        super(MobileNetV4Student, self).__init__()

        self.num_classes = num_classes
        self.model_variant = model_variant

        # 根据变体选择模型
        variant_map = {
            'small': 'mobilenetv4_conv_small',
            'medium': 'mobilenetv4_conv_medium',
            'large': 'mobilenetv4_conv_large',
            'hybrid_medium': 'mobilenetv4_hybrid_medium',
            'hybrid_large': 'mobilenetv4_hybrid_large'
        }

        if model_variant not in variant_map:
            raise ValueError(f"Invalid model_variant: {model_variant}. "
                           f"Choose from {list(variant_map.keys())}")

        model_name = variant_map[model_variant]

        # 创建 MobileNetV4 backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # 移除分类头
        )

        # 获取特征维度（不同变体的特征维度不同）
        # 通过前向传播一个 dummy input 来获取特征维度
        with torch.no_grad():
            dummy_input = torch.randn(2, 3, 224, 224)
            dummy_features = self.backbone(dummy_input)
            self.feature_dim = dummy_features.shape[1]

        print(f"MobileNetV4-{model_variant} feature dimension: {self.feature_dim}")

        # Classification head
        # 使用两层全连接网络，中间层维度为特征维度的 1/4
        hidden_dim = max(128, self.feature_dim // 4)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(hidden_dim, num_classes)
        )

        # 初始化分类头权重
        self._init_classifier_weights()

    def _init_classifier_weights(self):
        """初始化分类头权重"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """
        前向传播

        Args:
            x: 输入张量，形状 [B, 3, 224, 224]

        Returns:
            logits: 输出 logits，形状 [B, num_classes]
        """
        # 提取特征
        features = self.backbone(x)  # [B, feature_dim]

        # 分类
        logits = self.classifier(features)  # [B, num_classes]

        return logits

    def get_features(self, x):
        """
        提取特征（不进行分类）

        Args:
            x: 输入张量，形状 [B, 3, 224, 224]

        Returns:
            features: 特征张量，形状 [B, feature_dim]
        """
        return self.backbone(x)

    def freeze_backbone(self):
        """冻结 MobileNetV4 backbone"""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """解冻 MobileNetV4 backbone"""
        for param in self.backbone.parameters():
            param.requires_grad = True

    def get_model_info(self):
        """获取模型信息"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        return {
            'variant': self.model_variant,
            'feature_dim': self.feature_dim,
            'num_classes': self.num_classes,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'model_size_mb': total_params * 4 / (1024 ** 2)  # 假设 float32
        }


class MobileNetV4HybridStudent(nn.Module):
    """
    MobileNetV4 Hybrid 学生模型（Conv + Transformer 混合架构）

    这个变体结合了卷积和 Transformer，在保持高效的同时提供更强的表达能力
    适合需要更高精度的场景

    Args:
        num_classes (int): 输出类别数. Default: 2
        pretrained (bool): 是否使用预训练权重. Default: True
        dropout_rate (float): 分类头的 Dropout 率. Default: 0.2
        size (str): 模型大小. Default: 'medium'
            可选: 'medium', 'large'
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.2, size='medium'):
        super(MobileNetV4HybridStudent, self).__init__()

        self.num_classes = num_classes
        self.size = size

        # 选择混合模型
        if size == 'medium':
            model_name = 'mobilenetv4_hybrid_medium'
        elif size == 'large':
            model_name = 'mobilenetv4_hybrid_large'
        else:
            raise ValueError(f"Invalid size: {size}. Choose from ['medium', 'large']")

        # 创建 backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0
        )

        # 获取特征维度
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            dummy_features = self.backbone(dummy_input)
            self.feature_dim = dummy_features.shape[1]

        print(f"MobileNetV4-Hybrid-{size} feature dimension: {self.feature_dim}")

        # Classification head
        hidden_dim = max(128, self.feature_dim // 4)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(hidden_dim, num_classes)
        )

        self._init_classifier_weights()

    def _init_classifier_weights(self):
        """初始化分类头权重"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """前向传播"""
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits

    def get_features(self, x):
        """提取特征"""
        return self.backbone(x)

    def freeze_backbone(self):
        """冻结 backbone"""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """解冻 backbone"""
        for param in self.backbone.parameters():
            param.requires_grad = True


if __name__ == "__main__":
    print("=" * 80)
    print("Testing MobileNetV4 Student Models")
    print("=" * 80)

    # 测试不同变体
    variants = ['small', 'medium', 'large']

    for variant in variants:
        print(f"\n{'=' * 80}")
        print(f"Testing MobileNetV4-{variant}...")
        print('=' * 80)

        model = MobileNetV4Student(
            num_classes=2,
            pretrained=False,  # 测试时不下载预训练权重
            model_variant=variant
        )

        # 打印模型信息
        info = model.get_model_info()
        print(f"\nModel Info:")
        print(f"  Variant: {info['variant']}")
        print(f"  Feature Dimension: {info['feature_dim']}")
        print(f"  Total Parameters: {info['total_params']:,}")
        print(f"  Trainable Parameters: {info['trainable_params']:,}")
        print(f"  Model Size: {info['model_size_mb']:.2f} MB")

        # 创建 dummy input
        batch_size = 4
        dummy_input = torch.randn(batch_size, 3, 224, 224)

        # 前向传播
        output = model(dummy_input)

        # 检查输出形状
        print(f"\nInput shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        assert output.shape == (batch_size, 2), "Output shape mismatch!"

        # 测试特征提取
        features = model.get_features(dummy_input)
        print(f"Feature shape: {features.shape}")
        assert features.shape == (batch_size, info['feature_dim']), "Feature shape mismatch!"

        print(f"\n✓ MobileNetV4-{variant} test passed!")

    # 测试混合模型
    print(f"\n{'=' * 80}")
    print("Testing MobileNetV4-Hybrid-Medium...")
    print('=' * 80)

    hybrid_model = MobileNetV4HybridStudent(
        num_classes=2,
        pretrained=False,
        size='medium'
    )

    total_params = sum(p.numel() for p in hybrid_model.parameters())
    print(f"\nTotal Parameters: {total_params:,}")

    output = hybrid_model(dummy_input)
    print(f"Output shape: {output.shape}")
    assert output.shape == (batch_size, 2), "Output shape mismatch!"

    print("\n✓ MobileNetV4-Hybrid test passed!")

    print("\n" + "=" * 80)
    print("All tests passed! ✓")
    print("=" * 80)
