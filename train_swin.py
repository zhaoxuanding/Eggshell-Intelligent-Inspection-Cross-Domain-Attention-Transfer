"""
Train Swin Transformer Teacher Model
文件名: train_swin.py
"""
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import os
import time
import json
import torch
import torch.nn as nn
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

# 导入配置
# 假设这些文件都在你的项目目录中
from config import (
    DATA_ROOT, ModelConfig, TrainConfig, DataConfig, DeviceConfig, LogConfig,
    create_directories, print_config, set_seed
)

# 导入模型和数据
from models.swin_classifier import SwinClassifier
from data import get_data_loaders
from utils.metrics import MetricsTracker
from utils.visualization import (
    plot_training_curves, plot_confusion_matrix,
    plot_roc_curve, save_training_history
)

class SwinTrainer:
    """Swin Transformer训练器"""

    def __init__(self):
        # 1. 设置随机种子
        set_seed()

        # 2. 创建必要的日志/检查点目录
        create_directories()

        # === 自动修复补丁: 解决 ValueError: test directory not found ===
        # 在调用数据加载器之前，检查并创建缺失的 test 目录
        test_dir = os.path.join(DATA_ROOT, 'test')
        if not os.path.exists(test_dir):
            print(f"Warning: 'test' directory not found at {test_dir}.")
            print("Auto-creating empty 'test' directory to bypass DataLoader error...")
            os.makedirs(test_dir, exist_ok=True)
        # ========================================================

        # 3. 打印配置
        print_config()

        # 4. 设置设备
        self.device = DeviceConfig.DEVICE
        print(f"Using device: {self.device}")

        # 5. 加载数据
        print("\n" + "=" * 60)
        print("Loading Data...")
        print("=" * 60)
        
        # 获取数据加载器
        data_dict = get_data_loaders(
            DATA_ROOT,
            batch_size=TrainConfig.BATCH_SIZE,
            num_workers=TrainConfig.NUM_WORKERS
        )
        
        self.train_loader = data_dict['train']
        self.val_loader = data_dict['val']
        self.class_weights = data_dict['class_weights'].to(self.device)
        self.class_to_idx = data_dict['class_to_idx']
        self.idx_to_class = data_dict['idx_to_class']

        # 6. 创建模型
        print("\n" + "=" * 60)
        print("Creating Swin Transformer Model...")
        print("=" * 60)
        
        self.model = SwinClassifier(
            num_classes=ModelConfig.NUM_CLASSES,
            pretrained=ModelConfig.PRETRAINED,
            dropout_rate=ModelConfig.DROPOUT_RATE,
            model_name=ModelConfig.SWIN_MODEL_NAME
        ).to(self.device)

        # === 调试检查: 验证分类头是否正确 ===
        print("\n[DEBUG] Verifying Model Head:")
        # 通常 Swin 的分类头叫 'head'，timm 中可能有所不同，这里尝试打印最后一层
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'head'):
             # 如果 SwinClassifier 封装了一层，且内部是用 timm
            print(f"  Internal Head Structure: {self.model.model.head}")
        elif hasattr(self.model, 'head'):
            print(f"  Head Structure: {self.model.head}")
        else:
            print("  Could not automatically find 'head' attribute, printing full model structure (last lines):")
            print(str(self.model)[-500:]) # 打印最后500字符查看
        
        # 检查参数
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        # =================================

        # 7. 创建优化器（差异化学习率）
        backbone_params = []
        classifier_params = []
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            else:
                classifier_params.append(param)

        self.optimizer = torch.optim.AdamW([
            {'params': backbone_params, 'lr': TrainConfig.LR_BACKBONE},
            {'params': classifier_params, 'lr': TrainConfig.LR_CLASSIFIER}
        ], weight_decay=TrainConfig.WEIGHT_DECAY)

        # 8. 创建学习率调度器
        if TrainConfig.SCHEDULER == 'cosine':
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=TrainConfig.NUM_EPOCHS
            )
        elif TrainConfig.SCHEDULER == 'step':
            self.scheduler = torch.optim.lr_scheduler.StepLR(
                self.optimizer, step_size=10, gamma=0.1
            )
        elif TrainConfig.SCHEDULER == 'plateau':
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', factor=TrainConfig.SCHEDULER_FACTOR,
                patience=TrainConfig.SCHEDULER_PATIENCE
            )

        # 9. 创建损失函数（使用类别权重处理不平衡）
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weights)

        # 10. 混合精度训练
        self.scaler = GradScaler() if TrainConfig.MIXED_PRECISION else None

        # 11. 初始化训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }

        # 最佳模型跟踪
        self.best_val_acc = 0.0
        self.best_epoch = 0
        self.epochs_no_improve = 0

    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}/{TrainConfig.NUM_EPOCHS} [Train]")

        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 前向传播（混合精度）
            if TrainConfig.MIXED_PRECISION:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            # 反向传播
            self.optimizer.zero_grad()

            if TrainConfig.MIXED_PRECISION:
                self.scaler.scale(loss).backward()
                if TrainConfig.GRADIENT_CLIP:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), TrainConfig.GRADIENT_CLIP)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if TrainConfig.GRADIENT_CLIP:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), TrainConfig.GRADIENT_CLIP)
                self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': f"{running_loss / (batch_idx + 1):.4f}",
                'acc': f"{100. * correct / total:.2f}%"
            })

        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = correct / total

        return epoch_loss, epoch_acc

    @torch.no_grad()
    def validate(self, epoch):
        """验证"""
        self.model.eval()
        running_loss = 0.0
        metrics_tracker = MetricsTracker(num_classes=ModelConfig.NUM_CLASSES)

        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch}/{TrainConfig.NUM_EPOCHS} [Val]  ")

        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)

            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # 统计
            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            metrics_tracker.update(predicted, labels, probs)

        epoch_loss = running_loss / len(self.val_loader)
        metrics = metrics_tracker.get_metrics()

        return epoch_loss, metrics

    def train(self):
        """完整训练流程"""
        print("\n" + "=" * 60)
        print("Starting Training...")
        print("=" * 60)

        start_time = time.time()

        for epoch in range(1, TrainConfig.NUM_EPOCHS + 1):
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)

            # 验证
            val_loss, val_metrics = self.validate(epoch)
            val_acc = val_metrics['accuracy']

            # 更新学习率
            if TrainConfig.SCHEDULER == 'plateau':
                self.scheduler.step(val_loss)
            else:
                # 只有当 scheduler 不是 plateau 时才无参数 step
                try:
                    self.scheduler.step()
                except TypeError:
                    self.scheduler.step(val_loss) # 防止万一还是 plateau

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)

            # 打印信息
            print(f"\nEpoch {epoch}/{TrainConfig.NUM_EPOCHS} Summary:")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
            print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc*100:.2f}%")
            print(f"  Val F1:     {val_metrics['f1']:.4f} | Val Precision: {val_metrics['precision']:.4f}")

            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.epochs_no_improve = 0

                save_path = os.path.join('checkpoints', 'best_swin_teacher.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_acc': val_acc,
                    'val_loss': val_loss,
                    'history': self.history,
                    'class_to_idx': self.class_to_idx
                }, save_path)

                print(f"  >>> Best model saved! (New Best Val Acc: {val_acc*100:.2f}%)")
            else:
                self.epochs_no_improve += 1
                print(f"  (No improvement for {self.epochs_no_improve} epochs. Best: {self.best_val_acc*100:.2f}%)")

            # 早停
            if TrainConfig.EARLY_STOPPING and self.epochs_no_improve >= TrainConfig.EARLY_STOPPING_PATIENCE:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # 训练完成
        total_time = time.time() - start_time
        print("\n" + "=" * 60)
        print("Training Completed!")
        print("=" * 60)
        print(f"Total training time: {total_time / 60:.2f} minutes")
        print(f"Best validation accuracy: {self.best_val_acc*100:.2f}% (Epoch {self.best_epoch})")

        # 保存训练结果
        self.save_results()

    def save_results(self):
        """保存训练结果"""
        print("\nSaving results...")

        # 保存训练历史 json
        with open(os.path.join('results', 'swin_training_history.json'), 'w') as f:
            json.dump(self.history, f, indent=4)

        # 绘制训练曲线 (如果开启)
        if LogConfig.PLOT_TRAINING_CURVES:
            try:
                plot_training_curves(
                    self.history,
                    save_path=os.path.join('results', 'swin_training_curves.png')
                )
            except Exception as e:
                print(f"Warning: Failed to plot curves: {e}")

        # 保存文本历史
        try:
            save_training_history(
                self.history,
                save_path=os.path.join('results', 'swin_training_history.txt')
            )
        except Exception as e:
            print(f"Warning: Failed to save text history: {e}")

        print("Results saved to 'results/' directory")


def main():
    """主函数"""
    try:
        trainer = SwinTrainer()
        trainer.train()
    except Exception as e:
        print(f"\n❌ Critical Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()