"""
Configuration File for Hybrid Egg Classifier

This file contains all hyperparameters and paths for training, validation, and testing.

============================================
IMPORTANT: 数据集路径配置
============================================
请在下方修改 DATA_ROOT 为你的数据集路径
============================================
"""

import os
import torch


# ============================================
# 数据集路径配置 - 请根据实际情况修改
# ============================================

# 服务器数据集路径（推荐使用）
DATA_ROOT = "/root/autodl-tmp/egg/datasets_split"  # 服务器上的分割后数据集

# 本地数据集路径（用于本地测试）
# DATA_ROOT = "datasets_split"  # 本地分割后的数据集

# 如果数据集在其他位置，请修改为绝对路径，例如：
# Windows 示例:
# DATA_ROOT = "D:/projects/egg/datasets_split"
# DATA_ROOT = "E:/data/egg_classification/datasets_split"

# Linux/Mac 示例:
# DATA_ROOT = "/home/user/egg/datasets_split"
# DATA_ROOT = "/data/egg_classification/datasets_split"

# 注意：使用 split_dataset.py 脚本分割数据集后，
# 数据集目录结构应为 datasets_split/

# 数据集目录结构应为：
# DATA_ROOT/
#   ├── train/
#   │   ├── Damaged/
#   │   └── Not Damaged/
#   └── val/
#       ├── Damaged/
#       └── Not Damaged/
#
# 使用 split_dataset.py 脚本可以自动生成此结构


# ============================================
# 模型保存路径配置
# ============================================
CHECKPOINT_DIR = "checkpoints"  # 模型检查点保存目录
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")  # 最佳模型路径
LAST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "last_model.pth")  # 最后一个epoch的模型

# 结果保存路径
RESULTS_DIR = "results"  # 结果保存目录（图表、日志等）
LOGS_DIR = "logs"  # 训练日志目录


# ============================================
# 模型配置
# ============================================
class ModelConfig:
    """模型架构配置"""
    # 基本配置
    NUM_CLASSES = 2  # 类别数量（Damaged / Not Damaged）
    PRETRAINED = True  # 是否使用预训练权重
    FREEZE_BACKBONE = False  # 是否冻结backbone（端到端训练设为False）

    # 特征维度
    RESNET_DIM = 512  # ResNet18输出特征维度
    SWIN_DIM = 768  # Swin Transformer输出特征维度
    FUSION_DIM = 512  # 融合后的特征维度

    # 注意力配置
    NUM_ATTENTION_HEADS = 8  # 注意力头数量

    # 分类头配置
    DROPOUT_RATE = 0.5  # Dropout比率

    # Swin Transformer模型名称
    SWIN_MODEL_NAME = 'swin_tiny_patch4_window7_224'


# ============================================
# 训练配置
# ============================================
class TrainConfig:
    """训练超参数配置"""
    # 基本训练参数
    BATCH_SIZE = 48  # 批次大小（适配20GB显存，从16增加到48）
    NUM_EPOCHS = 50  # 训练轮数
    NUM_WORKERS = 8  # 数据加载线程数（20GB显存环境建议8-16）

    # 优化器配置
    OPTIMIZER = 'adamw'  # 优化器类型
    WEIGHT_DECAY = 0.01  # 权重衰减

    # 学习率配置（差异化学习率）
    LR_BACKBONE = 1e-5  # Backbone学习率（ResNet和Swin）
    LR_FUSION = 1e-3  # 融合模块学习率
    LR_CLASSIFIER = 1e-3  # 分类头学习率

    # 学习率调度器
    SCHEDULER = 'cosine'  # 学习率调度器类型: 'cosine', 'step', 'plateau'
    SCHEDULER_PATIENCE = 5  # ReduceLROnPlateau的patience
    SCHEDULER_FACTOR = 0.5  # ReduceLROnPlateau的factor

    # 早停配置
    EARLY_STOPPING = True  # 是否启用早停
    EARLY_STOPPING_PATIENCE = 10  # 早停patience（验证集loss连续N轮不下降则停止）

    # 混合精度训练
    MIXED_PRECISION = True  # 是否启用混合精度训练（节省显存，加速训练）

    # 梯度累积（可选，用于模拟更大的batch size）
    GRADIENT_ACCUMULATION_STEPS = 1  # 梯度累积步数（1表示不使用）

    # 梯度裁剪
    GRADIENT_CLIP = 1.0  # 梯度裁剪阈值（None表示不裁剪）

    # 保存配置
    SAVE_EVERY_N_EPOCHS = 5  # 每N个epoch保存一次检查点
    SAVE_BEST_ONLY = True  # 是否只保存最佳模型


# ============================================
# 数据配置
# ============================================
class DataConfig:
    """数据处理配置"""
    # 图像尺寸
    IMAGE_SIZE = 224  # 输入图像尺寸

    # 数据增强参数（训练集）
    RANDOM_CROP_SCALE = (0.8, 1.0)  # RandomResizedCrop的scale范围
    HORIZONTAL_FLIP_PROB = 0.5  # 水平翻转概率
    VERTICAL_FLIP_PROB = 0.3  # 垂直翻转概率
    ROTATION_DEGREES = 30  # 随机旋转角度范围
    COLOR_JITTER_BRIGHTNESS = 0.2  # 亮度抖动
    COLOR_JITTER_CONTRAST = 0.2  # 对比度抖动
    COLOR_JITTER_SATURATION = 0.2  # 饱和度抖动
    COLOR_JITTER_HUE = 0.1  # 色调抖动

    # ImageNet归一化参数
    NORMALIZE_MEAN = [0.485, 0.456, 0.406]
    NORMALIZE_STD = [0.229, 0.224, 0.225]

    # 类别名称
    CLASS_NAMES = ['Damaged', 'Not Damaged']


# ============================================
# 设备配置
# ============================================
class DeviceConfig:
    """设备和计算配置"""
    # 自动检测可用设备
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 是否使用多GPU
    USE_MULTI_GPU = False  # 如果有多个GPU，设为True

    # 随机种子（保证可重复性）
    SEED = 42


# ============================================
# 日志和可视化配置
# ============================================
class LogConfig:
    """日志和可视化配置"""
    # 日志频率
    PRINT_FREQ = 10  # 每N个batch打印一次训练信息

    # TensorBoard
    USE_TENSORBOARD = False  # 是否使用TensorBoard（需要安装tensorboard）
    TENSORBOARD_DIR = os.path.join(LOGS_DIR, 'tensorboard')

    # 可视化
    PLOT_TRAINING_CURVES = True  # 是否绘制训练曲线
    PLOT_CONFUSION_MATRIX = True  # 是否绘制混淆矩阵
    PLOT_ROC_CURVE = True  # 是否绘制ROC曲线
    PLOT_SAMPLE_PREDICTIONS = True  # 是否绘制样本预测


# ============================================
# 辅助函数
# ============================================
def create_directories():
    """创建必要的目录"""
    directories = [
        CHECKPOINT_DIR,
        RESULTS_DIR,
        LOGS_DIR
    ]

    if LogConfig.USE_TENSORBOARD:
        directories.append(LogConfig.TENSORBOARD_DIR)

    for directory in directories:
        os.makedirs(directory, exist_ok=True)

    print("Created directories:")
    for directory in directories:
        print(f"  - {directory}")


def print_config():
    """打印配置信息"""
    print("\n" + "=" * 60)
    print("Configuration Summary")
    print("=" * 60)

    print("\n[Data Configuration]")
    print(f"  Data Root: {DATA_ROOT}")
    print(f"  Image Size: {DataConfig.IMAGE_SIZE}")
    print(f"  Batch Size: {TrainConfig.BATCH_SIZE}")
    print(f"  Num Workers: {TrainConfig.NUM_WORKERS}")

    print("\n[Model Configuration]")
    print(f"  Num Classes: {ModelConfig.NUM_CLASSES}")
    print(f"  Pretrained: {ModelConfig.PRETRAINED}")
    print(f"  Freeze Backbone: {ModelConfig.FREEZE_BACKBONE}")
    print(f"  Fusion Dim: {ModelConfig.FUSION_DIM}")

    print("\n[Training Configuration]")
    print(f"  Num Epochs: {TrainConfig.NUM_EPOCHS}")
    print(f"  LR Backbone: {TrainConfig.LR_BACKBONE}")
    print(f"  LR Fusion: {TrainConfig.LR_FUSION}")
    print(f"  LR Classifier: {TrainConfig.LR_CLASSIFIER}")
    print(f"  Mixed Precision: {TrainConfig.MIXED_PRECISION}")
    print(f"  Early Stopping: {TrainConfig.EARLY_STOPPING}")

    print("\n[Device Configuration]")
    print(f"  Device: {DeviceConfig.DEVICE}")
    print(f"  CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  GPU Name: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    print("\n" + "=" * 60 + "\n")


def set_seed(seed=None):
    """设置随机种子以保证可重复性"""
    if seed is None:
        seed = DeviceConfig.SEED

    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")


if __name__ == "__main__":
    # 测试配置
    print("Testing Configuration...")

    # 打印配置
    print_config()

    # 创建目录
    create_directories()

    # 设置随机种子
    set_seed()

    # 检查数据集路径
    if os.path.exists(DATA_ROOT):
        print(f"\n✓ Dataset directory found: {DATA_ROOT}")

        # 检查子目录
        for split in ['train', 'val', 'test']:
            split_dir = os.path.join(DATA_ROOT, split)
            if os.path.exists(split_dir):
                print(f"  ✓ {split} directory exists")
            else:
                print(f"  ✗ {split} directory NOT found")
    else:
        print(f"\n✗ Dataset directory NOT found: {DATA_ROOT}")
        print("  Please update DATA_ROOT in config.py to point to your dataset")

    print("\n✓ Configuration test completed!")
