"""
Visualization Tools for Training and Evaluation

This module provides functions to visualize:
- Training curves (loss and accuracy)
- Confusion matrix
- ROC curve
- Sample predictions
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from PIL import Image
import torch


def plot_training_curves(history, save_path='training_curves.png'):
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history (dict): Dictionary containing training history with keys:
            - 'train_loss': List of training losses per epoch
            - 'val_loss': List of validation losses per epoch
            - 'train_acc': List of training accuracies per epoch
            - 'val_acc': List of validation accuracies per epoch
        save_path (str): Path to save the plot
    """
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training curves saved to {save_path}")
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path='confusion_matrix.png',
                         normalize=False, title='Confusion Matrix'):
    """
    Plot confusion matrix as a heatmap.

    Args:
        cm (np.ndarray): Confusion matrix [num_classes, num_classes]
        class_names (list): List of class names
        save_path (str): Path to save the plot
        normalize (bool): Whether to normalize the confusion matrix
        title (str): Title for the plot
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', square=True,
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count' if not normalize else 'Proportion'},
                annot_kws={'size': 14})

    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=13, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')
    plt.xticks(fontsize=11)
    plt.yticks(fontsize=11, rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")
    plt.close()


def plot_roc_curve(fpr, tpr, auc, save_path='roc_curve.png', title='ROC Curve'):
    """
    Plot ROC curve.

    Args:
        fpr (list or np.ndarray): False positive rates
        tpr (list or np.ndarray): True positive rates
        auc (float): Area under the curve
        save_path (str): Path to save the plot
        title (str): Title for the plot
    """
    plt.figure(figsize=(10, 8))

    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
             label='Random Classifier')

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    plt.title(title, fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved to {save_path}")
    plt.close()


def plot_sample_predictions(images, true_labels, pred_labels, class_names,
                           probabilities=None, save_path='sample_predictions.png',
                           num_samples=16):
    """
    Plot a grid of sample images with their predictions.

    Args:
        images (torch.Tensor): Batch of images [B, 3, H, W]
        true_labels (torch.Tensor or list): True labels [B]
        pred_labels (torch.Tensor or list): Predicted labels [B]
        class_names (list): List of class names
        probabilities (torch.Tensor or list, optional): Prediction probabilities [B, num_classes]
        save_path (str): Path to save the plot
        num_samples (int): Number of samples to plot
    """
    # Convert to numpy
    if isinstance(images, torch.Tensor):
        images = images.cpu().numpy()
    if isinstance(true_labels, torch.Tensor):
        true_labels = true_labels.cpu().numpy()
    if isinstance(pred_labels, torch.Tensor):
        pred_labels = pred_labels.cpu().numpy()
    if probabilities is not None and isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.cpu().numpy()

    # Limit number of samples
    num_samples = min(num_samples, len(images))

    # Calculate grid size
    cols = 4
    rows = (num_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten() if num_samples > 1 else [axes]

    # Denormalize images (ImageNet normalization)
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)

    for idx in range(num_samples):
        # Denormalize image
        img = images[idx] * std + mean
        img = np.clip(img, 0, 1)
        img = np.transpose(img, (1, 2, 0))

        # Plot image
        axes[idx].imshow(img)
        axes[idx].axis('off')

        # Create title
        true_class = class_names[true_labels[idx]]
        pred_class = class_names[pred_labels[idx]]
        is_correct = true_labels[idx] == pred_labels[idx]

        if probabilities is not None:
            prob = probabilities[idx][pred_labels[idx]]
            title = f"True: {true_class}\nPred: {pred_class} ({prob:.2%})"
        else:
            title = f"True: {true_class}\nPred: {pred_class}"

        # Color: green if correct, red if wrong
        color = 'green' if is_correct else 'red'
        axes[idx].set_title(title, fontsize=10, color=color, fontweight='bold')

    # Hide unused subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Sample predictions saved to {save_path}")
    plt.close()


def save_training_history(history, save_path='training_history.txt'):
    """
    Save training history to a text file.

    Args:
        history (dict): Dictionary containing training history
        save_path (str): Path to save the history
    """
    with open(save_path, 'w') as f:
        f.write("Training History\n")
        f.write("=" * 50 + "\n\n")

        epochs = len(history['train_loss'])
        f.write(f"Total Epochs: {epochs}\n\n")

        f.write(f"{'Epoch':<8} {'Train Loss':<12} {'Val Loss':<12} "
                f"{'Train Acc':<12} {'Val Acc':<12}\n")
        f.write("-" * 60 + "\n")

        for i in range(epochs):
            f.write(f"{i+1:<8} {history['train_loss'][i]:<12.4f} "
                   f"{history['val_loss'][i]:<12.4f} "
                   f"{history['train_acc'][i]:<12.4f} "
                   f"{history['val_acc'][i]:<12.4f}\n")

        # Best epoch
        best_epoch = np.argmax(history['val_acc']) + 1
        best_val_acc = max(history['val_acc'])
        f.write("\n" + "=" * 50 + "\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best Validation Accuracy: {best_val_acc:.4f}\n")

    print(f"Training history saved to {save_path}")


if __name__ == "__main__":
    # Test visualization functions
    print("Testing Visualization Functions...")

    # Create dummy training history
    epochs = 20
    history = {
        'train_loss': [1.0 - 0.04 * i + np.random.rand() * 0.1 for i in range(epochs)],
        'val_loss': [1.0 - 0.03 * i + np.random.rand() * 0.15 for i in range(epochs)],
        'train_acc': [0.5 + 0.02 * i + np.random.rand() * 0.05 for i in range(epochs)],
        'val_acc': [0.5 + 0.015 * i + np.random.rand() * 0.08 for i in range(epochs)]
    }

    # Test plot_training_curves
    plot_training_curves(history, 'test_training_curves.png')

    # Test plot_confusion_matrix
    cm = np.array([[45, 5], [3, 47]])
    class_names = ['Damaged', 'Not Damaged']
    plot_confusion_matrix(cm, class_names, 'test_confusion_matrix.png')

    # Test plot_roc_curve
    fpr = np.linspace(0, 1, 100)
    tpr = np.sqrt(fpr)  # Dummy ROC curve
    auc = 0.85
    plot_roc_curve(fpr, tpr, auc, 'test_roc_curve.png')

    # Test save_training_history
    save_training_history(history, 'test_training_history.txt')

    print("\n✓ Visualization functions test passed!")
    print("Check the generated test images and text file.")
