"""
推理脚本 - Hybrid Egg Classifier

对单张图片进行预测

使用方式：
    python inference.py --image path/to/image.jpg
    python inference.py --image path/to/image.jpg --model checkpoints/best_model.pth
"""

import argparse
import os
import torch
from PIL import Image
import matplotlib.pyplot as plt

from config import ModelConfig, DataConfig, DeviceConfig
from models import HybridEggClassifier
from data import get_transforms


def load_model(model_path, device):
    """加载训练好的模型"""
    model = HybridEggClassifier(
        num_classes=ModelConfig.NUM_CLASSES,
        pretrained=False,
        fusion_dim=ModelConfig.FUSION_DIM,
        dropout_rate=ModelConfig.DROPOUT_RATE
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model


def predict_image(model, image_path, device):
    """对单张图片进行预测"""
    # 加载图片
    image = Image.open(image_path).convert('RGB')

    # 应用变换
    transform = get_transforms('test')
    image_tensor = transform(image).unsqueeze(0).to(device)

    # 预测
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = probs.max(1)

    return predicted.item(), confidence.item(), probs[0].cpu().numpy()


def visualize_prediction(image_path, predicted_class, confidence, class_names, save_path=None):
    """可视化预测结果"""
    # 加载原始图片
    image = Image.open(image_path).convert('RGB')

    # 创建图表
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # 显示图片
    ax.imshow(image)
    ax.axis('off')

    # 添加预测结果
    pred_name = class_names[predicted_class]
    color = 'green' if predicted_class == 1 else 'red'  # Not Damaged: green, Damaged: red

    title = f"Prediction: {pred_name}\nConfidence: {confidence:.2%}"
    ax.set_title(title, fontsize=16, fontweight='bold', color=color, pad=20)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Prediction visualization saved to {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Egg Classification Inference')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth',
                       help='Path to trained model (default: checkpoints/best_model.pth)')
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save prediction visualization (optional)')

    args = parser.parse_args()

    # 检查文件是否存在
    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return

    if not os.path.exists(args.model):
        print(f"Error: Model file not found: {args.model}")
        print("Please train the model first using train.py")
        return

    # 设置设备
    device = DeviceConfig.DEVICE
    print(f"Using device: {device}")

    # 加载模型
    print(f"Loading model from {args.model}...")
    model = load_model(args.model, device)
    print("Model loaded successfully")

    # 类别名称
    class_names = DataConfig.CLASS_NAMES

    # 预测
    print(f"\nPredicting image: {args.image}")
    predicted_class, confidence, probs = predict_image(model, args.image, device)

    # 打印结果
    print("\n" + "=" * 50)
    print("Prediction Results")
    print("=" * 50)
    print(f"Predicted Class: {class_names[predicted_class]}")
    print(f"Confidence: {confidence:.2%}")
    print("\nClass Probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}: {probs[i]:.2%}")
    print("=" * 50)

    # 可视化
    visualize_prediction(args.image, predicted_class, confidence, class_names, args.save)


if __name__ == "__main__":
    main()
