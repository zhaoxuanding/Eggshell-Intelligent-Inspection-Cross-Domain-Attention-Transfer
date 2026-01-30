"""
Metrics Calculation for Model Evaluation

This module provides functions to calculate various classification metrics:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC-AUC
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)


class MetricsTracker:
    """
    Track and calculate metrics during training and evaluation.

    This class accumulates predictions and labels, then calculates
    various metrics on demand.
    """

    def __init__(self, num_classes=2):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        """Reset all tracked values."""
        self.predictions = []
        self.labels = []
        self.probabilities = []

    def update(self, preds, labels, probs=None):
        """
        Update tracker with new predictions and labels.

        Args:
            preds: Predicted class indices [B]
            labels: Ground truth labels [B]
            probs: Predicted probabilities [B, num_classes] (optional)
        """
        if isinstance(preds, torch.Tensor):
            preds = preds.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        if probs is not None and isinstance(probs, torch.Tensor):
            probs = probs.cpu().numpy()

        self.predictions.extend(preds.tolist())
        self.labels.extend(labels.tolist())

        if probs is not None:
            self.probabilities.extend(probs.tolist())

    def get_metrics(self):
        """
        Calculate all metrics.

        Returns:
            dict: Dictionary containing all metrics
        """
        if len(self.predictions) == 0:
            return {}

        preds = np.array(self.predictions)
        labels = np.array(self.labels)

        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(labels, preds, average='binary', zero_division=0),
            'recall': recall_score(labels, preds, average='binary', zero_division=0),
            'f1': f1_score(labels, preds, average='binary', zero_division=0),
        }

        # Calculate per-class metrics
        precision_per_class = precision_score(labels, preds, average=None, zero_division=0)
        recall_per_class = recall_score(labels, preds, average=None, zero_division=0)
        f1_per_class = f1_score(labels, preds, average=None, zero_division=0)

        metrics['precision_per_class'] = precision_per_class.tolist()
        metrics['recall_per_class'] = recall_per_class.tolist()
        metrics['f1_per_class'] = f1_per_class.tolist()

        # Confusion matrix
        cm = confusion_matrix(labels, preds)
        metrics['confusion_matrix'] = cm.tolist()

        # ROC-AUC (if probabilities are available)
        if len(self.probabilities) > 0:
            probs = np.array(self.probabilities)
            # For binary classification, use probability of positive class
            if self.num_classes == 2:
                try:
                    metrics['roc_auc'] = roc_auc_score(labels, probs[:, 1])
                except:
                    metrics['roc_auc'] = 0.0
            else:
                try:
                    metrics['roc_auc'] = roc_auc_score(
                        labels, probs, multi_class='ovr', average='macro'
                    )
                except:
                    metrics['roc_auc'] = 0.0

        return metrics

    def get_confusion_matrix(self):
        """Get confusion matrix."""
        if len(self.predictions) == 0:
            return None
        return confusion_matrix(np.array(self.labels), np.array(self.predictions))

    def get_roc_data(self):
        """
        Get ROC curve data for plotting.

        Returns:
            dict: Dictionary with 'fpr', 'tpr', 'thresholds', 'auc'
        """
        if len(self.probabilities) == 0 or self.num_classes != 2:
            return None

        labels = np.array(self.labels)
        probs = np.array(self.probabilities)[:, 1]  # Probability of positive class

        fpr, tpr, thresholds = roc_curve(labels, probs)
        auc = roc_auc_score(labels, probs)

        return {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist(),
            'auc': float(auc)
        }


def calculate_metrics(predictions, labels, probabilities=None, class_names=None):
    """
    Calculate classification metrics.

    Args:
        predictions: Predicted class indices [N]
        labels: Ground truth labels [N]
        probabilities: Predicted probabilities [N, num_classes] (optional)
        class_names: List of class names (optional)

    Returns:
        dict: Dictionary containing all metrics
    """
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    if probabilities is not None and isinstance(probabilities, torch.Tensor):
        probabilities = probabilities.cpu().numpy()

    # Basic metrics
    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, average='binary', zero_division=0)
    recall = recall_score(labels, predictions, average='binary', zero_division=0)
    f1 = f1_score(labels, predictions, average='binary', zero_division=0)

    # Per-class metrics
    precision_per_class = precision_score(labels, predictions, average=None, zero_division=0)
    recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(labels, predictions)

    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'precision_per_class': precision_per_class.tolist(),
        'recall_per_class': recall_per_class.tolist(),
        'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist()
    }

    # ROC-AUC (if probabilities are available)
    if probabilities is not None:
        num_classes = probabilities.shape[1]
        if num_classes == 2:
            # Binary classification
            try:
                auc = roc_auc_score(labels, probabilities[:, 1])
                metrics['roc_auc'] = float(auc)
            except:
                metrics['roc_auc'] = 0.0
        else:
            # Multi-class classification
            try:
                auc = roc_auc_score(labels, probabilities, multi_class='ovr', average='macro')
                metrics['roc_auc'] = float(auc)
            except:
                metrics['roc_auc'] = 0.0

    # Print metrics
    print("\n" + "=" * 50)
    print("Classification Metrics")
    print("=" * 50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1']:.4f}")

    if 'roc_auc' in metrics:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    # Per-class metrics
    if class_names is not None:
        print("\nPer-Class Metrics:")
        for i, class_name in enumerate(class_names):
            print(f"\n{class_name}:")
            print(f"  Precision: {metrics['precision_per_class'][i]:.4f}")
            print(f"  Recall:    {metrics['recall_per_class'][i]:.4f}")
            print(f"  F1-Score:  {metrics['f1_per_class'][i]:.4f}")

    # Confusion matrix
    print("\nConfusion Matrix:")
    print(cm)

    if class_names is not None:
        print(f"\n         Predicted")
        print(f"         {class_names[0]:<15} {class_names[1]:<15}")
        print(f"Actual")
        for i, class_name in enumerate(class_names):
            print(f"{class_name:<10} {cm[i, 0]:<15} {cm[i, 1]:<15}")

    print("=" * 50)

    return metrics


if __name__ == "__main__":
    # Test metrics calculation
    print("Testing Metrics Calculation...")

    # Create dummy predictions and labels
    np.random.seed(42)
    n_samples = 100
    labels = np.random.randint(0, 2, n_samples)
    predictions = np.random.randint(0, 2, n_samples)
    probabilities = np.random.rand(n_samples, 2)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)

    # Test MetricsTracker
    print("\nTesting MetricsTracker...")
    tracker = MetricsTracker(num_classes=2)
    tracker.update(predictions, labels, probabilities)
    metrics = tracker.get_metrics()
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"F1-Score: {metrics['f1']:.4f}")

    # Test calculate_metrics
    print("\nTesting calculate_metrics...")
    class_names = ['Damaged', 'Not Damaged']
    metrics = calculate_metrics(predictions, labels, probabilities, class_names)

    print("\n✓ Metrics calculation test passed!")
