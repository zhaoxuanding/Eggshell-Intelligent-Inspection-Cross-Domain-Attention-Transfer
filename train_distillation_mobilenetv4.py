"""
Knowledge Distillation: Swin-T → MobileNetV4

从 Swin Transformer 教师模型蒸馏知识到 MobileNetV4 学生模型
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import os
import time
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# 导入配置
from config import (
    DATA_ROOT, ModelConfig, TrainConfig, DataConfig, DeviceConfig, LogConfig,
    create_directories, set_seed
)

# 导入模型和数据
from models.swin_classifier import SwinClassifier
from models.student_mobilenetv4 import MobileNetV4Student, MobileNetV4HybridStudent
from data import get_data_loaders
from utils.metrics import MetricsTracker
from utils.visualization import (
    plot_training_curves, save_training_history
)


class DistillationConfig:
    """蒸馏配置"""
    # 温度参数
    TEMPERATURE = 4.0

    # 损失权重
    ALPHA = 0.3  # 硬标签损失权重
    BETA = 0.5   # 软标签损失权重（KD损失）
    GAMMA = 0.2  # 特征蒸馏损失权重

    # 训练配置
    NUM_EPOCHS = 40
    BATCH_SIZE = 48
    NUM_WORKERS = 8

    # 学习率
    LR_BACKBONE = 1e-4  # 学生backbone学习率
    LR_CLASSIFIER = 1e-3  # 学生分类头学习率

    # 学生模型配置
    STUDENT_VARIANT = 'medium'  # 'small', 'medium', 'large', 'hybrid_medium', 'hybrid_large'

    # 教师模型路径
    TEACHER_CHECKPOINT = 'checkpoints/best_swin_teacher.pth'


class DistillationLoss(nn.Module):
    """
    组合蒸馏损失

    Total Loss = α * Hard Loss + β * Soft Loss + γ * Feature Loss
    """

    def __init__(self, temperature=4.0, alpha=0.3, beta=0.5, gamma=0.2):
        super(DistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.ce_loss = nn.CrossEntropyLoss()
        self.kl_loss = nn.KLDivLoss(reduction='batchmean')
        self.mse_loss = nn.MSELoss()
        self.feature_proj = None  # 特征投影层（延迟初始化）

    def forward(self, student_logits, teacher_logits, student_features, teacher_features, labels):
        """
        计算蒸馏损失

        Args:
            student_logits: 学生模型输出 [B, num_classes]
            teacher_logits: 教师模型输出 [B, num_classes]
            student_features: 学生特征 [B, student_dim]
            teacher_features: 教师特征 [B, teacher_dim]
            labels: 真实标签 [B]

        Returns:
            total_loss: 总损失
            loss_dict: 各项损失的字典
        """
        # 1. 硬标签损失（交叉熵）
        hard_loss = self.ce_loss(student_logits, labels)

        # 2. 软标签损失（KL散度）
        # 使用温度软化logits
        soft_student = F.log_softmax(student_logits / self.temperature, dim=1)
        soft_teacher = F.softmax(teacher_logits / self.temperature, dim=1)
        soft_loss = self.kl_loss(soft_student, soft_teacher) * (self.temperature ** 2)

        # 3. 特征蒸馏损失（MSE）
        # 需要对齐特征维度
        if student_features.shape[1] != teacher_features.shape[1]:
            # 使用线性投影对齐维度
            if self.feature_proj is None:
                self.feature_proj = nn.Linear(
                    student_features.shape[1],
                    teacher_features.shape[1]
                ).to(student_features.device)

            student_features_aligned = self.feature_proj(student_features)
        else:
            student_features_aligned = student_features

        # 归一化特征
        student_features_norm = F.normalize(student_features_aligned, p=2, dim=1)
        teacher_features_norm = F.normalize(teacher_features, p=2, dim=1)

        feature_loss = self.mse_loss(student_features_norm, teacher_features_norm)

        # 总损失
        total_loss = (self.alpha * hard_loss +
                     self.beta * soft_loss +
                     self.gamma * feature_loss)

        loss_dict = {
            'total': total_loss.item(),
            'hard': hard_loss.item(),
            'soft': soft_loss.item(),
            'feature': feature_loss.item()
        }

        return total_loss, loss_dict


class DistillationTrainer:
    """蒸馏训练器"""

    def __init__(self):
        # 设置随机种子
        set_seed()

        # 创建必要的目录
        create_directories()

        # 设置设备
        self.device = DeviceConfig.DEVICE
        print(f"Using device: {self.device}")

        # 加载数据
        print("\n" + "=" * 60)
        print("Loading Data...")
        print("=" * 60)
        data_dict = get_data_loaders(
            DATA_ROOT,
            batch_size=DistillationConfig.BATCH_SIZE,
            num_workers=DistillationConfig.NUM_WORKERS
        )
        self.train_loader = data_dict['train']
        self.val_loader = data_dict['val']
        self.class_weights = data_dict['class_weights'].to(self.device)
        self.class_to_idx = data_dict['class_to_idx']
        self.idx_to_class = data_dict['idx_to_class']

        # 加载教师模型
        print("\n" + "=" * 60)
        print("Loading Teacher Model (Swin Transformer)...")
        print("=" * 60)
        self.teacher = self._load_teacher_model()
        self.teacher.eval()  # 教师模型始终处于评估模式

        # 冻结教师模型
        for param in self.teacher.parameters():
            param.requires_grad = False

        # 创建学生模型
        print("\n" + "=" * 60)
        print(f"Creating Student Model (MobileNetV4-{DistillationConfig.STUDENT_VARIANT})...")
        print("=" * 60)

        if DistillationConfig.STUDENT_VARIANT in ['hybrid_medium', 'hybrid_large']:
            size = DistillationConfig.STUDENT_VARIANT.replace('hybrid_', '')
            self.student = MobileNetV4HybridStudent(
                num_classes=ModelConfig.NUM_CLASSES,
                pretrained=ModelConfig.PRETRAINED,
                dropout_rate=ModelConfig.DROPOUT_RATE,
                size=size
            ).to(self.device)
        else:
            self.student = MobileNetV4Student(
                num_classes=ModelConfig.NUM_CLASSES,
                pretrained=ModelConfig.PRETRAINED,
                dropout_rate=ModelConfig.DROPOUT_RATE,
                model_variant=DistillationConfig.STUDENT_VARIANT
            ).to(self.device)

        # 打印学生模型信息
        if hasattr(self.student, 'get_model_info'):
            info = self.student.get_model_info()
            print(f"\nStudent Model Info:")
            print(f"  Variant: {info['variant']}")
            print(f"  Feature Dimension: {info['feature_dim']}")
            print(f"  Total Parameters: {info['total_params']:,}")
            print(f"  Trainable Parameters: {info['trainable_params']:,}")
            print(f"  Model Size: {info['model_size_mb']:.2f} MB")
        else:
            total_params = sum(p.numel() for p in self.student.parameters())
            trainable_params = sum(p.numel() for p in self.student.parameters() if p.requires_grad)
            print(f"  Total Parameters: {total_params:,}")
            print(f"  Trainable Parameters: {trainable_params:,}")

        # 创建优化器（差异化学习率）
        backbone_params = []
        classifier_params = []
        for name, param in self.student.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                classifier_params.append(param)

        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': DistillationConfig.LR_BACKBONE},
            {'params': classifier_params, 'lr': DistillationConfig.LR_CLASSIFIER}
        ], weight_decay=TrainConfig.WEIGHT_DECAY)

        # 创建学习率调度器
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=DistillationConfig.NUM_EPOCHS
        )

        # 创建蒸馏损失函数
        self.criterion = DistillationLoss(
            temperature=DistillationConfig.TEMPERATURE,
            alpha=DistillationConfig.ALPHA,
            beta=DistillationConfig.BETA,
            gamma=DistillationConfig.GAMMA
        )

        # 混合精度训练
        self.scaler = GradScaler() if TrainConfig.MIXED_PRECISION else None

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_loss_hard': [],
            'train_loss_soft': [],
            'train_loss_feature': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        # 最佳模型跟踪
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.epochs_no_improve = 0

    def _load_teacher_model(self):
        """加载教师模型"""
        teacher = SwinClassifier(
            num_classes=ModelConfig.NUM_CLASSES,
            pretrained=False,  # 从检查点加载
            model_name=ModelConfig.SWIN_MODEL_NAME
        ).to(self.device)

        # 加载检查点
        if os.path.exists(DistillationConfig.TEACHER_CHECKPOINT):
            checkpoint = torch.load(DistillationConfig.TEACHER_CHECKPOINT, map_location=self.device)
            teacher.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded teacher model from {DistillationConfig.TEACHER_CHECKPOINT}")
            print(f"  Teacher Val Acc: {checkpoint.get('val_acc', 'N/A')}")
        else:
            raise FileNotFoundError(
                f"Teacher checkpoint not found: {DistillationConfig.TEACHER_CHECKPOINT}\n"
                f"Please train the teacher model first using train_swin.py"
            )

        return teacher

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.student.train()
        self.teacher.eval()

        running_loss = 0.0
        running_loss_hard = 0.0
        running_loss_soft = 0.0
        running_loss_feature = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{DistillationConfig.NUM_EPOCHS} [Train]")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            if TrainConfig.MIXED_PRECISION:
                with autocast():
                    # 学生模型
                    student_logits = self.student(images)
                    student_features = self.student.get_features(images)

                    # 教师模型（不计算梯度）
                    with torch.no_grad():
                        teacher_logits = self.teacher(images)
                        teacher_features = self.teacher.get_features(images)

                    # 计算蒸馏损失
                    loss, loss_dict = self.criterion(
                        student_logits, teacher_logits,
                        student_features, teacher_features,
                        labels
                    )
            else:
                # 学生模型
                student_logits = self.student(images)
                student_features = self.student.get_features(images)

                # 教师模型
                with torch.no_grad():
                    teacher_logits = self.teacher(images)
                    teacher_features = self.teacher.get_features(images)

                # 计算蒸馏损失
                loss, loss_dict = self.criterion(
                    student_logits, teacher_logits,
                    student_features, teacher_features,
                    labels
                )

            # 反向传播
            self.optimizer.zero_grad()

            if TrainConfig.MIXED_PRECISION:
                self.scaler.scale(loss).backward()
                if TrainConfig.GRADIENT_CLIP:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), TrainConfig.GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if TrainConfig.GRADIENT_CLIP:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), TrainConfig.GRADIENT_CLIP)
                self.optimizer.step()

            # 统计
            running_loss += loss_dict['total']
            running_loss_hard += loss_dict['hard']
            running_loss_soft += loss_dict['soft']
            running_loss_feature += loss_dict['feature']

            _, predicted = student_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_loss_hard = running_loss_hard / len(self.train_loader)
        epoch_loss_soft = running_loss_soft / len(self.train_loader)
        epoch_loss_feature = running_loss_feature / len(self.train_loader)
        epoch_acc = correct / total

        return epoch_loss, epoch_loss_hard, epoch_loss_soft, epoch_loss_feature, epoch_acc

    @torch.no_grad()
    def validate(self, epoch):
        """验证"""
        self.student.eval()
        running_loss = 0.0
        metrics_tracker = MetricsTracker(num_classes=ModelConfig.NUM_CLASSES)

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{DistillationConfig.NUM_EPOCHS} [Val]  ")

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 学生模型前向传播
            student_logits = self.student(images)
            student_features = self.student.get_features(images)

            # 教师模型前向传播
            teacher_logits = self.teacher(images)
            teacher_features = self.teacher.get_features(images)

            # 计算损失
            loss, _ = self.criterion(
                student_logits, teacher_logits,
                student_features, teacher_features,
                labels
            )

            # 统计
            running_loss += loss.item()
            probs = torch.softmax(student_logits, dim=1)
            _, predicted = student_logits.max(1)

            metrics_tracker.update(predicted, labels, probs)

        epoch_loss = running_loss / len(self.val_loader)
        metrics = metrics_tracker.get_metrics()

        return epoch_loss, metrics

    def train(self):
        """完整训练流程"""
        print("\n" + "=" * 60)
        print("Starting Distillation Training...")
        print(f"Teacher: Swin Transformer")
        print(f"Student: MobileNetV4-{DistillationConfig.STUDENT_VARIANT}")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(1, DistillationConfig.NUM_EPOCHS + 1):
            # 训练
            train_loss, train_loss_hard, train_loss_soft, train_loss_feature, train_acc = self.train_epoch(epoch)

            # 验证
            val_loss, val_metrics = self.validate(epoch)
            val_acc = val_metrics['accuracy']

            # 更新学习率
            self.scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_loss_hard'].append(train_loss_hard)
            self.history['train_loss_soft'].append(train_loss_soft)
            self.history['train_loss_feature'].append(train_loss_feature)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 打印信息
            print(f"\nEpoch {epoch}/{DistillationConfig.NUM_EPOCHS}:")
            print(f"  Train Loss: {train_loss:.4f} (Hard: {train_loss_hard:.4f}, Soft: {train_loss_soft:.4f}, Feature: {train_loss_feature:.4f})")
            print(f"  Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}, Val Precision: {val_metrics['precision']:.4f}")

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.epochs_no_improve = 0

                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.student.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'history': self.history,
                    'class_to_idx': self.class_to_idx,
                    'student_variant': DistillationConfig.STUDENT_VARIANT
                }, os.path.join('checkpoints', f'best_mobilenetv4_{DistillationConfig.STUDENT_VARIANT}_student.pth'))

                print(f"  ✓ Best model saved! (Val Acc: {val_acc:.4f})")
            else:
                self.epochs_no_improve += 1

            # 早停
            if TrainConfig.EARLY_STOPPING and self.epochs_no_improve >= TrainConfig.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # 训练完成
        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("Distillation Training Completed!")
        print("=" * 60)
        print(f"Total training time: {total_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.4f} (Epoch {self.best_epoch})")

        # 保存训练结果
        self.save_results()

    def save_results(self):
        """保存训练结果"""
        print("\nSaving results...")

        # 保存训练历史
        with open(os.path.join('results', f'mobilenetv4_{DistillationConfig.STUDENT_VARIANT}_distillation_history.json'), 'w') as f:
            json.dump(self.history, f, indent=4)

        # 绘制训练曲线
        if LogConfig.PLOT_TRAINING_CURVES:
            plot_training_curves(
                self.history,
                save_path=os.path.join('results', f'mobilenetv4_{DistillationConfig.STUDENT_VARIANT}_training_curves.png')
            )

        # 保存文本历史
        save_training_history(
            self.history,
            save_path=os.path.join('results', f'mobilenetv4_{DistillationConfig.STUDENT_VARIANT}_training_history.txt')
        )

        print("Results saved to 'results/' directory")


def main():
    """主函数"""
    print("=" * 80)
    print("Knowledge Distillation: Swin-T → MobileNetV4")
    print("=" * 80)
    print(f"\nConfiguration:")
    print(f"  Student Variant: {DistillationConfig.STUDENT_VARIANT}")
    print(f"  Temperature: {DistillationConfig.TEMPERATURE}")
    print(f"  Loss Weights: α={DistillationConfig.ALPHA}, β={DistillationConfig.BETA}, γ={DistillationConfig.GAMMA}")
    print(f"  Batch Size: {DistillationConfig.BATCH_SIZE}")
    print(f"  Epochs: {DistillationConfig.NUM_EPOCHS}")

    trainer = DistillationTrainer()
    trainer.train()


if __name__ == "__main__":
    main()
