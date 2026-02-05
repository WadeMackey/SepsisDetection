"""Visualization functions for Sepsis Detection.

This module provides plotting utilities for dataset exploration
and training metrics visualization.
"""

import random
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from .config import FEATURE_NAMES


def plot_training_metrics(
    train_losses: list[float],
    val_losses: list[float],
    val_accuracies: list[float],
    figsize: tuple[int, int] = (20, 10),
) -> None:
    """Plot training and validation metrics over epochs.

    Args:
        train_losses: List of training losses per epoch.
        val_losses: List of validation losses per epoch.
        val_accuracies: List of validation accuracies per epoch.
        figsize: Figure size as (width, height).
    """
    epochs_range = range(1, len(train_losses) + 1)

    plt.figure(figsize=figsize)

    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_losses, label="Train Loss")
    plt.plot(epochs_range, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, val_accuracies, label="Val Accuracy", color="green")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_dataset_overview(
    X: np.ndarray,
    y: np.ndarray,
    sample_idx: Optional[int] = None,
    figsize: tuple[int, int] = (20, 10),
) -> None:
    """Plot dataset label distribution and a sample time-series.

    Args:
        X: Feature array of shape (n_samples, seq_len, n_features).
        y: Label array of shape (n_samples,).
        sample_idx: Index of sample to plot. If None, a random sample is chosen.
        figsize: Figure size as (width, height).
    """
    plt.figure(figsize=figsize)

    # Label distribution
    plt.subplot(1, 2, 1)
    unique_labels, counts = np.unique(y, return_counts=True)
    colors = ["steelblue", "coral"]
    bars = plt.bar(
        ["No Sepsis (0)", "Sepsis (1)"][:len(unique_labels)],
        counts,
        color=colors[:len(unique_labels)],
    )
    plt.title("Sepsis Label Distribution")
    plt.xlabel("Label")
    plt.ylabel("Count")

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            str(count),
            ha="center",
            va="bottom",
        )

    # Sample time-series
    if sample_idx is None:
        sample_idx = random.randint(0, X.shape[0] - 1)

    sample = X[sample_idx]
    time_axis = range(sample.shape[0])

    plt.subplot(1, 2, 2)
    feature_labels = FEATURE_NAMES[:-1]  # Exclude approx_age for cleaner plot

    for i, label in enumerate(feature_labels):
        plt.plot(time_axis, sample[:, i], label=label)

    plt.title(f"Sample Admission Time-Series (idx={sample_idx}, label={y[sample_idx]})")
    plt.xlabel("Hours from Admission")
    plt.ylabel("Value")
    plt.legend()

    plt.tight_layout()
    plt.show()


def plot_feature_distributions(
    X: np.ndarray,
    y: np.ndarray,
    figsize: tuple[int, int] = (15, 10),
) -> None:
    """Plot feature distributions for sepsis vs non-sepsis patients.

    Args:
        X: Feature array of shape (n_samples, seq_len, n_features).
        y: Label array of shape (n_samples,).
        figsize: Figure size as (width, height).
    """
    feature_labels = FEATURE_NAMES[:-1]  # Exclude approx_age
    n_features = len(feature_labels)

    fig, axes = plt.subplots(2, 3, figsize=figsize)
    axes = axes.flatten()

    # Compute mean feature values per admission
    X_mean = X.mean(axis=1)

    for i, (ax, label) in enumerate(zip(axes, feature_labels)):
        sepsis_vals = X_mean[y == 1, i]
        non_sepsis_vals = X_mean[y == 0, i]

        ax.hist(non_sepsis_vals, bins=30, alpha=0.5, label="No Sepsis", color="steelblue")
        ax.hist(sepsis_vals, bins=30, alpha=0.5, label="Sepsis", color="coral")
        ax.set_title(f"{label} Distribution")
        ax.set_xlabel("Mean Value")
        ax.set_ylabel("Count")
        ax.legend()

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    figsize: tuple[int, int] = (8, 6),
) -> None:
    """Plot a confusion matrix.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        figsize: Figure size as (width, height).
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=figsize)
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()

    classes = ["No Sepsis", "Sepsis"]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    # Add text annotations
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.show()
