"""
Model evaluation module.
Computes accuracy, precision, recall, F1-score, and confusion matrix.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Class names for display
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model"
) -> Dict[str, Any]:
    """
    Evaluate model performance.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        model_name: Name for display
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Filter out unknown predictions for main metrics
    mask = y_pred != 6
    y_true_filtered = y_true[mask]
    y_pred_filtered = y_pred[mask]
    
    # Calculate metrics
    accuracy = accuracy_score(y_true_filtered, y_pred_filtered)
    precision = precision_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
    recall = recall_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
    f1 = f1_score(y_true_filtered, y_pred_filtered, average='weighted', zero_division=0)
    
    # Confusion matrix (6 classes only)
    cm = confusion_matrix(y_true_filtered, y_pred_filtered, labels=range(6))
    
    # Count unknown predictions
    unknown_count = np.sum(y_pred == 6)
    unknown_ratio = unknown_count / len(y_pred)
    
    results = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'confusion_matrix': cm,
        'unknown_predictions': unknown_count,
        'unknown_ratio': unknown_ratio,
        'total_samples': len(y_true),
        'evaluated_samples': len(y_true_filtered)
    }
    
    return results


def print_evaluation_report(results: Dict[str, Any]) -> None:
    """Print formatted evaluation report."""
    print("\n" + "="*60)
    print(f"  {results['model_name']} Evaluation Report")
    print("="*60)
    print(f"  Accuracy:  {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall:    {results['recall']:.4f}")
    print(f"  F1-Score:  {results['f1_score']:.4f}")
    print("-"*60)
    print(f"  Total samples:     {results['total_samples']}")
    print(f"  Evaluated samples: {results['evaluated_samples']}")
    print(f"  Unknown rejected:  {results['unknown_predictions']} ({results['unknown_ratio']*100:.1f}%)")
    print("="*60 + "\n")


def plot_confusion_matrix(
    cm: np.ndarray,
    model_name: str,
    save_path: str = None
) -> None:
    """
    Plot and optionally save confusion matrix.
    
    Args:
        cm: Confusion matrix
        model_name: Model name for title
        save_path: Path to save figure (optional)
    """
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title(f'{model_name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Confusion matrix saved to {save_path}")
    
    plt.close()


def compare_models(
    results_list: list,
    save_path: str = None
) -> None:
    """
    Compare multiple models and create comparison chart.
    
    Args:
        results_list: List of evaluation result dictionaries
        save_path: Path to save comparison figure
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    model_names = [r['model_name'] for r in results_list]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for i, results in enumerate(results_list):
        values = [results[m] for m in metrics]
        offset = width * (i - len(results_list)/2 + 0.5)
        ax.bar(x + offset, values, width, label=results['model_name'])
    
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
    ax.legend()
    ax.set_ylim(0, 1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Comparison chart saved to {save_path}")
    
    plt.close()


def get_per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Get detailed per-class classification report."""
    mask = y_pred != 6
    return classification_report(
        y_true[mask],
        y_pred[mask],
        target_names=CLASS_NAMES,
        zero_division=0
    )
