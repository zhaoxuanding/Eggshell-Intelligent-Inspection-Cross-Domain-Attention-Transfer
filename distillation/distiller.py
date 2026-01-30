"""
Knowledge Distillation Trainer

实现完整的知识蒸馏训练流程
"""

import os
import time
import json
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from .losses import DistillationLoss
from utils.metrics import MetricsTracker
from utils.visualization import plot_training_curves, save_training_history


class Distiller:
    """
    知识蒸馏训练器

    负责：
    1. 加载教师和学生模型
    2. 执行蒸馏训练
    3. 评估和保存模型
    """

    def __init__(self, teacher_model, student_model, train_loader, val_loader,
                 config, device='cuda'):
        """
        初始化蒸馏训练器

        Args:
            teacher_model: 教师模型
            student_model: 学生模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            config: 配置对象
            device: 设备
        """
        self.teacher = teacher_model.to(device)
        self.student = student_model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device

        # 冻结教师模型
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False

        # 创建优化器
        param_groups = self.student.get_parameter_groups(
            lr_backbone=config.LR_BACKBONE,
            lr_fusion=config.LR_FUSION,
            lr_classifier=config.LR_CLASSIFIER
        )
        self.optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=config.WEIGHT_DECAY
        )

        # 创建学习率调度器
        if config.SCHEDULER == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=config.NUM_EPOCHS
            )
        elif config.SCHEDULER == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10, gamma=0.1
            )
        elif config.SCHEDULER == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=0.5, patience=5
            )

        # 创建蒸馏损失函数
        self.distill_loss_fn = DistillationLoss(
            temperature=config.TEMPERATURE,
            alpha=config.ALPHA,
            beta=config.BETA,
            gamma=config.GAMMA,
            feature_dim_student=config.FEATURE_DIM_STUDENT,
            feature_dim_teacher=config.FEATURE_DIM_TEACHER
        ).to(device)

        # 混合精度训练
        self.scaler = GradScaler() if config.MIXED_PRECISION else None

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'loss_components': {
                'hard': [],
                'soft': [],
                'feature': []
            }
        }

        # 最佳模型跟踪
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.epochs_no_improve = 0

        print(f"\nDistiller initialized:")
        print(f"  Teacher parameters: {sum(p.numel() for p in self.teacher.parameters()):,}")
        print(f"  Student parameters: {sum(p.numel() for p in self.student.parameters()):,}")
        print(f"  Compression ratio: {sum(p.numel() for p in self.teacher.parameters()) / sum(p.numel() for p in self.student.parameters()):.2f}x")

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.student.train()
        self.teacher.eval()

        running_loss = 0.0
        correct = 0
        total = 0

        # 损失组件累积
        hard_loss_sum = 0.0
        soft_loss_sum = 0.0
        feature_loss_sum = 0.0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{self.config.NUM_EPOCHS} [Distill]")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 教师模型前向传播（不计算梯度）
            with torch.no_grad():
                if hasattr(self.teacher, 'forward') and 'return_features' in self.teacher.forward.__code__.co_varnames:
                    teacher_logits, teacher_feat_dict = self.teacher(images, return_features=True)
                    teacher_features = teacher_feat_dict.get('fused_feat', None)
                else:
                    # 如果教师模型不支持返回特征，只获取logits
                    teacher_logits = self.teacher(images)
                    teacher_features = None

            # 学生模型前向传播
            if self.config.MIXED_PRECISION:
                with autocast():
                    student_logits, student_feat_dict = self.student(images, return_features=True)
                    student_features = student_feat_dict['fused_feat']

                    # 计算蒸馏损失
                    loss, loss_dict = self.distill_loss_fn(
                        student_logits, teacher_logits, labels,
                        student_features, teacher_features
                    )
            else:
                student_logits, student_feat_dict = self.student(images, return_features=True)
                student_features = student_feat_dict['fused_feat']

                loss, loss_dict = self.distill_loss_fn(
                    student_logits, teacher_logits, labels,
                    student_features, teacher_features
                )

            # 反向传播
            self.optimizer.zero_grad()

            if self.config.MIXED_PRECISION:
                self.scaler.scale(loss).backward()
                if self.config.GRADIENT_CLIP:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.config.GRADIENT_CLIP:
                    torch.nn.utils.clip_grad_norm_(self.student.parameters(), self.config.GRADIENT_CLIP)
                self.optimizer.step()

            # 统计
            running_loss += loss.item()
            hard_loss_sum += loss_dict['hard']
            soft_loss_sum += loss_dict['soft']
            feature_loss_sum += loss_dict['feature']

            _, predicted = student_logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = correct / total

        # 记录损失组件
        self.history['loss_components']['hard'].append(hard_loss_sum / len(self.train_loader))
        self.history['loss_components']['soft'].append(soft_loss_sum / len(self.train_loader))
        self.history['loss_components']['feature'].append(feature_loss_sum / len(self.train_loader))

        return epoch_loss, epoch_acc

    @torch.no_grad()
    def validate(self, epoch):
        """验证"""
        self.student.eval()
        running_loss = 0.0
        metrics_tracker = MetricsTracker(num_classes=2)

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{self.config.NUM_EPOCHS} [Val]  ")

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 学生模型前向传播
            student_logits = self.student(images)

            # 计算损失（只用交叉熵）
            loss = nn.functional.cross_entropy(student_logits, labels)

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
        print("Starting Knowledge Distillation Training...")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(1, self.config.NUM_EPOCHS + 1):
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)

            # 验证
            val_loss, val_metrics = self.validate(epoch)
            val_acc = val_metrics['accuracy']

            # 更新学习率
            if self.config.SCHEDULER == 'plateau':
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 打印信息
            print(f"\nEpoch {epoch}/{self.config.NUM_EPOCHS}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}")
            print(f"  Loss Components - Hard: {self.history['loss_components']['hard'][-1]:.4f}, "
                  f"Soft: {self.history['loss_components']['soft'][-1]:.4f}, "
                  f"Feature: {self.history['loss_components']['feature'][-1]:.4f}")

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.epochs_no_improve = 0

                os.makedirs('checkpoints', exist_ok=True)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.student.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'history': self.history
                }, os.path.join('checkpoints', 'best_student_model.pth'))

                print(f"  ✓ Best student model saved! (Val Acc: {val_acc:.4f})")
            else:
                self.epochs_no_improve += 1

            # 早停
            if self.config.EARLY_STOPPING and self.epochs_no_improve >= self.config.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # 训练完成
        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("Distillation Training Completed!")
        print("=" * 60)
        print(f"Total training time: {total_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc:.4f} (Epoch {self.best_epoch})")

        # 保存结果
        self.save_results()

    def save_results(self):
        """保存训练结果"""
        print("\nSaving distillation results...")

        os.makedirs('results', exist_ok=True)

        # 保存训练历史
        with open(os.path.join('results', 'distillation_history.json'), 'w') as f:
            json.dump(self.history, f, indent=4)

        # 绘制训练曲线
        plot_training_curves(
            self.history,
            save_path=os.path.join('results', 'distillation_training_curves.png')
        )

        # 保存文本历史
        save_training_history(
            self.history,
            save_path=os.path.join('results', 'distillation_training_history.txt')
        )

        print("Distillation results saved to 'results/' directory")


if __name__ == "__main__":
    print("Distiller module - use train_distillation.py to run distillation training")
