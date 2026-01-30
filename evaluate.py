"""
评估脚本 - Hybrid Egg Classifier

在测试集上评估训练好的模型

使用前请确保：
1. 已训练好模型（checkpoints/best_model.pth存在）
2. 数据集路径配置正确

运行方式：
    python evaluate.py
"""

import os
import torch
import torch.nn as nn
from tqdm import tqdm

from config import DATA_ROOT, ModelConfig, TrainConfig, DataConfig, DeviceConfig
from models import HybridEggClassifier
from data import get_data_loaders
from utils.metrics import MetricsTracker, calculate_metrics
from utils.visualization import plot_confusion_matrix, plot_roc_curve, plot_sample_predictions


def evaluate():
    """评估模型"""
    print("=" * 60)
    print("Model Evaluation on Test Set")
    print("=" * 60)

    # 设置设备
    device = DeviceConfig.DEVICE
    print(f"Using device: {device}\n")

    # 加载数据
    print("Loading data...")
    data_dict = get_data_loaders(
        DATA_ROOT,
        batch_size=TrainConfig.BATCH_SIZE,
        num_workers=TrainConfig.NUM_WORKERS
    )
    test_loader = data_dict['test']
    class_names = list(data_dict['idx_to_class'].values())

    # 创建模型
    print("\nCreating model...")
    model = HybridEggClassifier(
        num_classes=ModelConfig.NUM_CLASSES,
        pretrained=False,  # 不需要预训练权重，我们会加载训练好的权重
        fusion_dim=ModelConfig.FUSION_DIM,
        dropout_rate=ModelConfig.DROPOUT_RATE
    ).to(device)

    # 加载训练好的模型
    model_path = os.path.join('checkpoints', 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"Error: Model file not found: {model_path}")
        print("Please train the model first using train.py")
        return

    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded (trained for {checkpoint['epoch']} epochs)")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.4f}\n")

    # 评估模式
    model.eval()

    # 评估
    print("Evaluating on test set...")
    metrics_tracker = MetricsTracker(num_classes=ModelConfig.NUM_CLASSES)

    # 用于可视化的样本
    sample_images = []
    sample_labels = []
    sample_preds = []
    sample_probs = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # 前向传播
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            # 更新指标
            metrics_tracker.update(predicted, labels, probs)

            # 保存一些样本用于可视化
            if len(sample_images) < 16:
                sample_images.append(images.cpu())
                sample_labels.append(labels.cpu())
                sample_preds.append(predicted.cpu())
                sample_probs.append(probs.cpu())

    # 计算指标
    metrics = metrics_tracker.get_metrics()

    # 打印指标
    calculate_metrics(
        metrics_tracker.predictions,
        metrics_tracker.labels,
        metrics_tracker.probabilities,
        class_names=class_names
    )

    # 保存可视化结果
    print("\nSaving visualization results...")

    # 混淆矩阵
    cm = metrics_tracker.get_confusion_matrix()
    plot_confusion_matrix(
        cm, class_names,
        save_path=os.path.join('results', 'test_confusion_matrix.png'),
        title='Test Set Confusion Matrix'
    )

    # ROC曲线
    roc_data = metrics_tracker.get_roc_data()
    if roc_data:
        plot_roc_curve(
            roc_data['fpr'], roc_data['tpr'], roc_data['auc'],
            save_path=os.path.join('results', 'test_roc_curve.png'),
            title='Test Set ROC Curve'
        )

    # 样本预测可视化
    if sample_images:
        sample_images = torch.cat(sample_images, dim=0)
        sample_labels = torch.cat(sample_labels, dim=0)
        sample_preds = torch.cat(sample_preds, dim=0)
        sample_probs = torch.cat(sample_probs, dim=0)

        plot_sample_predictions(
            sample_images, sample_labels, sample_preds, class_names,
            probabilities=sample_probs,
            save_path=os.path.join('results', 'test_sample_predictions.png'),
            num_samples=16
        )

    print("\n" + "=" * 60)
    print("Evaluation completed!")
    print("Results saved to 'results/' directory")
    print("=" * 60)


if __name__ == "__main__":
    evaluate()
