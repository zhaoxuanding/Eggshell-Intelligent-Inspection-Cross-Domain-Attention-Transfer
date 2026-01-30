"""
Knowledge Distillation Loss Functions

实现多种知识蒸馏损失：
1. KD Loss - 标准知识蒸馏损失（Hinton et al.）
2. Feature Distillation Loss - 中间特征蒸馏
3. Combined Distillation Loss - 组合损失
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KDLoss(nn.Module):
    """
    Knowledge Distillation Loss (Hinton et al., 2015)

    使用温度参数软化教师和学生的输出分布，然后计算KL散度

    Args:
        temperature (float): 温度参数，越大分布越平滑。默认：4.0
        alpha (float): KD损失的权重。默认：0.5
    """

    def __init__(self, temperature=4.0, alpha=0.5):
        super(KDLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

    def forward(self, student_logits, teacher_logits, labels=None):
        """
        计算KD损失

        Args:
            student_logits: 学生模型的logits [B, num_classes]
            teacher_logits: 教师模型的logits [B, num_classes]
            labels: 真实标签 [B]（可选，如果提供则计算组合损失）

        Returns:
            loss: KD损失
        """
        # 软化的概率分布
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)

        # KL散度损失
        kd_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)

        # 如果提供了标签，计算组合损失
        if labels is not None:
            ce_loss = F.cross_entropy(student_logits, labels)
            total_loss = self.alpha * kd_loss + (1 - self.alpha) * ce_loss
            return total_loss

        return kd_loss


class FeatureDistillationLoss(nn.Module):
    """
    Feature Distillation Loss

    对齐学生和教师模型的中间特征表示

    Args:
        feature_dim_student (int): 学生特征维度
        feature_dim_teacher (int): 教师特征维度
        loss_type (str): 损失类型，'mse' 或 'cosine'
    """

    def __init__(self, feature_dim_student, feature_dim_teacher, loss_type='mse'):
        super(FeatureDistillationLoss, self).__init__()

        self.loss_type = loss_type

        # 如果维度不同，添加投影层
        if feature_dim_student != feature_dim_teacher:
            self.projection = nn.Sequential(
                nn.Linear(feature_dim_student, feature_dim_teacher),
                nn.ReLU(inplace=True)
            )
        else:
            self.projection = nn.Identity()

    def forward(self, student_features, teacher_features):
        """
        计算特征蒸馏损失

        Args:
            student_features: 学生特征 [B, D_student]
            teacher_features: 教师特征 [B, D_teacher]

        Returns:
            loss: 特征蒸馏损失
        """
        # 投影学生特征到教师维度
        student_proj = self.projection(student_features)

        if self.loss_type == 'mse':
            # MSE损失
            loss = F.mse_loss(student_proj, teacher_features.detach())
        elif self.loss_type == 'cosine':
            # 余弦相似度损失
            loss = 1 - F.cosine_similarity(student_proj, teacher_features.detach(), dim=1).mean()
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        return loss


class DistillationLoss(nn.Module):
    """
    Combined Distillation Loss

    组合多种蒸馏损失：
    1. 硬标签损失（交叉熵）
    2. 软标签损失（KD）
    3. 特征蒸馏损失

    Args:
        temperature (float): KD温度参数
        alpha (float): 硬标签损失权重
        beta (float): 软标签损失权重
        gamma (float): 特征蒸馏损失权重
        feature_dim_student (int): 学生特征维度
        feature_dim_teacher (int): 教师特征维度
    """

    def __init__(self, temperature=4.0, alpha=0.3, beta=0.5, gamma=0.2,
                 feature_dim_student=256, feature_dim_teacher=512):
        super(DistillationLoss, self).__init__()

        assert abs(alpha + beta + gamma - 1.0) < 1e-6, "权重之和应该为1.0"

        self.temperature = temperature
        self.alpha = alpha  # 硬标签权重
        self.beta = beta    # 软标签权重
        self.gamma = gamma  # 特征权重

        # 硬标签损失
        self.ce_loss = nn.CrossEntropyLoss()

        # 软标签损失
        self.kl_div = nn.KLDivLoss(reduction='batchmean')

        # 特征蒸馏损失
        self.feature_loss = FeatureDistillationLoss(
            feature_dim_student=feature_dim_student,
            feature_dim_teacher=feature_dim_teacher,
            loss_type='mse'
        )

    def forward(self, student_logits, teacher_logits, labels,
                student_features=None, teacher_features=None):
        """
        计算组合蒸馏损失

        Args:
            student_logits: 学生logits [B, num_classes]
            teacher_logits: 教师logits [B, num_classes]
            labels: 真实标签 [B]
            student_features: 学生特征 [B, D_student]（可选）
            teacher_features: 教师特征 [B, D_teacher]（可选）

        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 1. 硬标签损失（交叉熵）
        hard_loss = self.ce_loss(student_logits, labels)

        # 2. 软标签损失（KD）
        student_soft = F.log_softmax(student_logits / self.temperature, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_div(student_soft, teacher_soft) * (self.temperature ** 2)

        # 3. 特征蒸馏损失
        if student_features is not None and teacher_features is not None:
            feat_loss = self.feature_loss(student_features, teacher_features)
        else:
            feat_loss = torch.tensor(0.0, device=student_logits.device)

        # 组合损失
        total_loss = (self.alpha * hard_loss +
                     self.beta * soft_loss +
                     self.gamma * feat_loss)

        # 返回各项损失用于监控
        loss_dict = {
            'total': total_loss.item(),
            'hard': hard_loss.item(),
            'soft': soft_loss.item(),
            'feature': feat_loss.item() if isinstance(feat_loss, torch.Tensor) else 0.0
        }

        return total_loss, loss_dict


class AttentionTransferLoss(nn.Module):
    """
    Attention Transfer Loss (Zagoruyko & Komodakis, 2017)

    迁移教师模型的注意力图到学生模型

    Args:
        p (int): 注意力图的范数。默认：2
    """

    def __init__(self, p=2):
        super(AttentionTransferLoss, self).__init__()
        self.p = p

    def forward(self, student_attention, teacher_attention):
        """
        计算注意力迁移损失

        Args:
            student_attention: 学生注意力图 [B, C, H, W] 或 [B, D]
            teacher_attention: 教师注意力图 [B, C, H, W] 或 [B, D]

        Returns:
            loss: 注意力迁移损失
        """
        # 归一化注意力图
        student_norm = self._normalize_attention(student_attention)
        teacher_norm = self._normalize_attention(teacher_attention)

        # 计算L2损失
        loss = F.mse_loss(student_norm, teacher_norm.detach())

        return loss

    def _normalize_attention(self, attention):
        """归一化注意力图"""
        if attention.dim() == 4:  # [B, C, H, W]
            # 对空间维度求和
            attention = attention.pow(self.p).sum(dim=1, keepdim=True)
            attention = attention.pow(1.0 / self.p)
        elif attention.dim() == 2:  # [B, D]
            attention = attention.pow(self.p).sum(dim=1, keepdim=True)
            attention = attention.pow(1.0 / self.p)

        # 归一化到[0, 1]
        attention = attention / (attention.max() + 1e-8)

        return attention


if __name__ == "__main__":
    # 测试蒸馏损失函数
    print("Testing Distillation Loss Functions...")

    batch_size = 8
    num_classes = 2
    feature_dim_student = 256
    feature_dim_teacher = 512

    # 创建虚拟数据
    student_logits = torch.randn(batch_size, num_classes)
    teacher_logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    student_features = torch.randn(batch_size, feature_dim_student)
    teacher_features = torch.randn(batch_size, feature_dim_teacher)

    # 测试KD Loss
    print("\n1. Testing KD Loss...")
    kd_loss_fn = KDLoss(temperature=4.0, alpha=0.5)
    kd_loss = kd_loss_fn(student_logits, teacher_logits, labels)
    print(f"   KD Loss: {kd_loss.item():.4f}")

    # 测试Feature Distillation Loss
    print("\n2. Testing Feature Distillation Loss...")
    feat_loss_fn = FeatureDistillationLoss(
        feature_dim_student=feature_dim_student,
        feature_dim_teacher=feature_dim_teacher,
        loss_type='mse'
    )
    feat_loss = feat_loss_fn(student_features, teacher_features)
    print(f"   Feature Loss: {feat_loss.item():.4f}")

    # 测试Combined Distillation Loss
    print("\n3. Testing Combined Distillation Loss...")
    distill_loss_fn = DistillationLoss(
        temperature=4.0,
        alpha=0.3,
        beta=0.5,
        gamma=0.2,
        feature_dim_student=feature_dim_student,
        feature_dim_teacher=feature_dim_teacher
    )
    total_loss, loss_dict = distill_loss_fn(
        student_logits, teacher_logits, labels,
        student_features, teacher_features
    )
    print(f"   Total Loss: {loss_dict['total']:.4f}")
    print(f"   Hard Loss: {loss_dict['hard']:.4f}")
    print(f"   Soft Loss: {loss_dict['soft']:.4f}")
    print(f"   Feature Loss: {loss_dict['feature']:.4f}")

    # 测试Attention Transfer Loss
    print("\n4. Testing Attention Transfer Loss...")
    at_loss_fn = AttentionTransferLoss(p=2)
    student_attn = torch.randn(batch_size, 64, 7, 7)
    teacher_attn = torch.randn(batch_size, 64, 7, 7)
    at_loss = at_loss_fn(student_attn, teacher_attn)
    print(f"   Attention Transfer Loss: {at_loss.item():.4f}")

    print("\n✓ All distillation loss tests passed!")
