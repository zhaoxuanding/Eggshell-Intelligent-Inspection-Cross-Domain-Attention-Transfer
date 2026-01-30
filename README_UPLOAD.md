# 上传包说明

本包包含 Swin-T → MobileNetV4 知识蒸馏项目的核心代码和结果。

## 📦 包含内容

### 1. 源代码
- `models/` - 模型定义
- `distillation/` - 蒸馏损失函数
- `data/` - 数据加载
- `utils/` - 工具函数
- 训练脚本和配置文件

### 2. 实验结果
- `results/` - 训练曲线、混淆矩阵等可视化结果
- `MODEL_STATS.md` - 详细参数统计
- `README.md` - 完整项目文档

### 3. 模型权重（精简版）
- `checkpoints/best_mobilev4_pure.pth` (9.72 MB) - 纯权重文件

## 🚀 快速开始

1. 安装依赖：
```bash
pip install torch>=2.0.0 torchvision>=0.15.0 timm>=0.9.0 numpy>=1.24.0 Pillow>=10.0.0 scikit-learn>=1.3.0 matplotlib>=3.7.0 seaborn>=0.12.0 tqdm>=4.65.0
```

2. 查看实验结果：
- 打开 `results/` 文件夹查看训练曲线
- 阅读 `MODEL_STATS.md` 了解详细统计

3. 使用模型推理：
```python
from models import MobileNetV4Student
import torch

model = MobileNetV4Student(num_classes=2, model_variant='medium')
checkpoint = torch.load('checkpoints/best_mobilev4_pure.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
```

## 📊 核心结果

- **学生模型准确率：** 99.38%
- **教师模型准确率：** 96.88%
- **准确率提升：** +2.50%
- **参数量压缩：** 68.09% (27.72M → 8.85M)
- **模型大小：** 9.72 MB (纯权重)

## 📝 注意事项

- 完整的训练好的模型（包含优化器状态）较大（101.87 MB），未包含在此包中
- 如需完整模型，请联系获取
- 数据集未包含在此包中

---

**项目完成时间：** 2026-01-30
