#!/usr/bin/env python3
"""Main entry point for Sepsis Detection training and evaluation.

This script provides a command-line interface for training the CNN-LSTM
sepsis detection model on MIMIC-III data.

Usage:
    python -m sepsis_detection
    python -m sepsis_detection --epochs 10 --lr 0.001
"""

import argparse
import os

import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .config import (
    BASE_DIR,
    DATASET_FILENAME,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CNN_OUT_CHANNELS,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_LSTM_HIDDEN_SIZE,
    DEFAULT_MAX_HOURS,
    DEFAULT_NUM_FEATURES,
    DEFAULT_TEST_SIZE,
    DEFAULT_VAL_SIZE,
    RANDOM_STATE,
)
from .data_processing import build_dataset, load_cached_dataset, save_dataset
from .dataset import SepsisDataset
from .models import CNNLSTMModel
from .training import evaluate, train_model
from .visualization import plot_dataset_overview, plot_training_metrics


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed argument namespace.
    """
    parser = argparse.ArgumentParser(
        description="Sepsis Detection using CNN-LSTM on MIMIC-III"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS})",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"Learning rate (default: {DEFAULT_LEARNING_RATE})",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--max-hours",
        type=int,
        default=DEFAULT_MAX_HOURS,
        help=f"Max hours from admission (default: {DEFAULT_MAX_HOURS})",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild dataset from raw MIMIC-III files",
    )
    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip visualization plots",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(BASE_DIR),
        help="Directory containing MIMIC-III CSV files",
    )

    return parser.parse_args()


def get_device() -> torch.device:
    """Get the best available device for computation.

    Returns:
        torch.device for 'cuda' if available, otherwise 'cpu'.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    return device


def main() -> None:
    """Main entry point for training and evaluation."""
    args = parse_args()

    # Set up paths
    base_dir = args.data_dir
    dataset_file = os.path.join(base_dir, DATASET_FILENAME)

    # Load or build dataset
    if os.path.exists(dataset_file) and not args.rebuild:
        X, y, patient_ids = load_cached_dataset(dataset_file)
    else:
        X, y, patient_ids = build_dataset(base_dir, max_hours=args.max_hours)
        save_dataset(X, y, patient_ids, dataset_file)

    print(f"Dataset shape: X={X.shape}, y={y.shape}")

    # Visualize dataset
    if not args.no_viz:
        plot_dataset_overview(X, y)

    # Split data: 70% train, 15% val, 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=DEFAULT_TEST_SIZE, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=DEFAULT_VAL_SIZE, random_state=RANDOM_STATE
    )

    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Create datasets and loaders
    train_ds = SepsisDataset(X_train, y_train)
    val_ds = SepsisDataset(X_val, y_val)
    test_ds = SepsisDataset(X_test, y_test)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False
    )

    # Initialize model
    model = CNNLSTMModel(
        num_features=DEFAULT_NUM_FEATURES,
        cnn_out_channels=DEFAULT_CNN_OUT_CHANNELS,
        lstm_hidden_size=DEFAULT_LSTM_HIDDEN_SIZE,
    )

    device = get_device()

    # Train model
    train_losses, val_losses, val_accuracies = train_model(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
        device=device,
    )

    # Evaluate on test set
    criterion = torch.nn.BCELoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")

    # Plot training metrics
    if not args.no_viz:
        plot_training_metrics(train_losses, val_losses, val_accuracies)


if __name__ == "__main__":
    main()
