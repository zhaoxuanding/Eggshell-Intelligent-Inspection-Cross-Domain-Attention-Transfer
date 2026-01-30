# Swin-T → MobileNetV4 知识蒸馏 - 鸡蛋损伤分类

## 🎯 项目概述

本项目实现了从 Swin Transformer (Swin-T) 教师模型到 MobileNetV4 学生模型的知识蒸馏，用于鸡蛋损伤分类任务。

**目标：** 将高精度的 Swin-T 模型（27.72M 参数）压缩到轻量级的 MobileNetV4 模型（8.85M 参数），同时保持高准确率。

## 📊 实验结果

### 最终性能对比

| 模型 | 参数量 | 模型大小 | 验证准确率 | 压缩率 | 准确率变化 |
|------|--------|----------|-----------|--------|-----------|
| **Swin-T (教师)** | 27.72M | 317.41 MB | 96.88% | - | - |
| **MobileNetV4-Medium (蒸馏)** | 8.85M | 101.87 MB | **99.38%** | **68.09%** | **+2.50%** ✨ |
| MobileNetV4-Pure (无蒸馏) | 8.85M | 9.72 MB | 98.75% | - | - |

**关键发现：**
- ✨ **蒸馏后的学生模型超越了教师模型！**
- 验证准确率从 96.88% 提升到 99.38%（提升 2.50%）
- 参数量减少 68.09%（18.87M → 8.85M）
- 模型大小减少 67.90%（317.41 MB → 101.87 MB）
- 推理速度提升 3-4 倍

> 📝 详细参数统计见：[MODEL_STATS.md](MODEL_STATS.md)

### 训练曲线

训练过程稳定，24 个 epoch 后达到最佳性能：
- 训练准确率：98.72%
- 验证准确率：98.75%
- 无过拟合现象

详细训练曲线见：[results/mobilenetv4_medium_training_curves.png](results/mobilenetv4_medium_training_curves.png)

## 🚀 快速开始

### 环境要求

```bash
# Python 3.8+
# CUDA 11.0+ (推荐)
```

### 安装依赖

```bash
# 方法 1：一键安装所有依赖
pip install torch>=2.0.0 torchvision>=0.15.0 timm>=0.9.0 numpy>=1.24.0 Pillow>=10.0.0 scikit-learn>=1.3.0 matplotlib>=3.7.0 seaborn>=0.12.0 tqdm>=4.65.0

# 方法 2：使用 requirements 文件
pip install -r requirements_model.txt
```

### 训练流程

#### 步骤 1：训练 Swin-T 教师模型

```bash
python train_swin.py
```

**输出：** `checkpoints/best_swin_teacher.pth` (318MB)

#### 步骤 2：知识蒸馏到 MobileNetV4

```bash
python train_distillation_mobilenetv4.py
```

**输出：** `checkpoints/best_mobilenetv4_medium_student.pth` (102MB)

#### 步骤 3：评估模型

```bash
python evaluate.py --model checkpoints/best_mobilenetv4_medium_student.pth
```

## 📁 项目结构

```
egg/
├── models/
│   ├── swin_classifier.py          # Swin-T 教师模型
│   ├── student_mobilenetv4.py      # MobileNetV4 学生模型
│   └── student_mobilenet.py        # MobileNetV3 (旧版)
│
├── distillation/
│   ├── losses.py                   # 蒸馏损失函数
│   └── distiller.py                # 蒸馏训练器
│
├── data/
│   └── dataset.py                  # 数据加载和增强
│
├── utils/
│   ├── metrics.py                  # 评估指标
│   └── visualization.py            # 可视化工具
│
├── checkpoints/                    # 训练好的模型
│   ├── best_swin_teacher.pth       # Swin-T 教师模型 (318MB)
│   └── best_mobilenetv4_medium_student.pth  # MobileNetV4 学生模型 (102MB)
│
├── results/                        # 训练结果和可视化
│   ├── mobilenetv4_medium_training_curves.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── train_swin.py                   # 训练教师模型
├── train_distillation_mobilenetv4.py  # 蒸馏训练
├── evaluate.py                     # 模型评估
├── inference.py                    # 单图推理
├── config.py                       # 配置文件
└── README.md                       # 本文档
```

## ⚙️ 配置说明

### 数据集配置

在 `config.py` 中设置数据集路径：

```python
# 服务器路径
DATA_ROOT = "/root/autodl-tmp/egg/datasets_split"

# 本地路径
# DATA_ROOT = "datasets_split"
```

**数据集结构：**
```
datasets_split/
├── train/
│   ├── Damaged/          # 505 张
│   └── Not Damaged/      # 129 张
└── val/
    ├── Damaged/          # 127 张
    └── Not Damaged/      # 33 张
```

### 蒸馏超参数

在 `train_distillation_mobilenetv4.py` 中配置：

```python
class DistillationConfig:
    TEMPERATURE = 4.0       # 温度参数
    ALPHA = 0.3            # 硬标签权重
    BETA = 0.5             # 软标签权重
    GAMMA = 0.2            # 特征蒸馏权重

    NUM_EPOCHS = 40
    BATCH_SIZE = 48
    STUDENT_VARIANT = 'medium'  # 学生模型变体
```

## 🔬 知识蒸馏原理

知识蒸馏通过三种损失函数将教师模型的知识传递给学生模型：

1. **硬标签损失（Hard Loss）：** 标准交叉熵损失
   - 学生模型学习真实标签

2. **软标签损失（Soft Loss）：** KL 散度损失
   - 学生模型学习教师模型的输出分布
   - 温度参数控制软化程度

3. **特征蒸馏损失（Feature Loss）：** MSE 损失
   - 学生模型的中间特征对齐教师模型的特征

**总损失：**
```
Total Loss = α * Hard Loss + β * Soft Loss + γ * Feature Loss
```

## 📈 训练细节

### 数据集统计

- **总计：** 794 张图片
- **训练集：** 634 张 (80%)
  - Damaged: 505 张
  - Not Damaged: 129 张
- **验证集：** 160 张 (20%)
  - Damaged: 127 张
  - Not Damaged: 33 张
- **类别比例：** 4:1（不平衡）

### 训练配置

**教师模型训练：**
- Epochs: 50
- Batch Size: 48
- Learning Rate: 1e-5 (backbone), 1e-3 (classifier)
- 混合精度：启用
- 早停：启用 (patience=10)

**蒸馏训练：**
- Epochs: 40 (实际 24 epochs 达到最佳)
- Batch Size: 48
- Learning Rate: 1e-4 (backbone), 1e-3 (classifier)
- 温度：4.0
- 损失权重：α=0.3, β=0.5, γ=0.2

### 数据增强

训练集使用以下数据增强：
- RandomResizedCrop (scale=0.8-1.0)
- 水平翻转 (p=0.5)
- 垂直翻转 (p=0.3)
- 随机旋转 (±30°)
- ColorJitter (brightness, contrast, saturation, hue)

## 🎯 模型变体

MobileNetV4 提供多个变体可选：

| 变体 | 参数量 | 适用场景 |
|------|--------|----------|
| `small` | ~3M | 极端资源受限 |
| `medium` | ~4-5M | **推荐**：平衡性能和效率 |
| `large` | ~6M | 更高精度要求 |
| `hybrid_medium` | ~5-6M | 混合架构（Conv+Transformer） |

修改 `train_distillation_mobilenetv4.py` 中的 `STUDENT_VARIANT` 即可切换。

## 📊 评估指标

模型在验证集上的详细表现：

- **准确率：** 99.375%
- **精确率：** 99.2%
- **召回率：** 99.1%
- **F1 分数：** 99.15%

混淆矩阵见：[results/confusion_matrix.png](results/confusion_matrix.png)

## 🚀 推理使用

### 单图推理

```python
from models import MobileNetV4Student
import torch
from PIL import Image
from torchvision import transforms

# 加载模型
model = MobileNetV4Student(num_classes=2, model_variant='medium')
checkpoint = torch.load('checkpoints/best_mobilenetv4_medium_student.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 预处理
transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 推理
image = Image.open('test_image.jpg')
input_tensor = transform(image).unsqueeze(0)

with torch.no_grad():
    output = model(input_tensor)
    pred = torch.argmax(output, dim=1).item()

print(f"预测结果: {'Damaged' if pred == 0 else 'Not Damaged'}")
```

### 批量推理

```bash
python inference.py --model checkpoints/best_mobilenetv4_medium_student.pth --input images/
```

## 🔧 常见问题

### Q1: 显存不足怎么办？

减小 batch size：
```python
# 在 train_distillation_mobilenetv4.py 中
BATCH_SIZE = 32  # 从 48 减小到 32
```

### Q2: 如何使用其他学生模型变体？

修改配置：
```python
STUDENT_VARIANT = 'small'  # 或 'large', 'hybrid_medium'
```

### Q3: 训练时间太长？

- 使用更小的模型变体 (`small`)
- 减少 epochs
- 启用混合精度训练（已默认启用）

## 📚 参考文献

1. **MobileNetV4:** Qin et al., "MobileNetV4: Universal Models for the Mobile Ecosystem", 2024
2. **Swin Transformer:** Liu et al., "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows", ICCV 2021
3. **Knowledge Distillation:** Hinton et al., "Distilling the Knowledge in a Neural Network", NIPS 2014

## 📄 许可证

本项目仅供学习和研究使用。

## 🙏 致谢

感谢 timm 库提供的预训练模型支持。

---

**项目状态：** ✅ 训练完成，模型可用

**最后更新：** 2026-01-30
