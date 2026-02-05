"""Sepsis Detection: CNN-LSTM model for early sepsis detection.

A deep learning model for predicting sepsis from ICU time-series data
using MIMIC-III clinical records.

Example usage:
    from sepsis_detection import CNNLSTMModel, SepsisDataset
    from sepsis_detection import build_dataset, train_model

    # Build dataset from MIMIC-III data
    X, y, patient_ids = build_dataset('/path/to/mimic')

    # Create PyTorch dataset
    dataset = SepsisDataset(X, y)

    # Initialize and train model
    model = CNNLSTMModel()
    train_losses, val_losses, val_accs = train_model(model, train_loader, val_loader)
"""

__version__ = "0.1.0"

# Config exports
from .config import (
    BASE_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_MAX_HOURS,
    FEATURE_NAMES,
    LAB_ITEMIDS,
    SEPSIS_ICD9_CODES,
    VITAL_ITEMIDS,
    map_itemid_to_feature,
)

# Data processing exports
from .data_processing import (
    build_dataset,
    load_admissions_features,
    load_cached_dataset,
    load_lab_events_features,
    load_sepsis_labels,
    load_vitals_features,
    save_dataset,
)

# Dataset exports
from .dataset import SepsisDataset

# Model exports
from .models import CNNLSTMModel

# Training exports
from .training import evaluate, load_model, save_model, train_model

# Visualization exports
from .visualization import (
    plot_confusion_matrix,
    plot_dataset_overview,
    plot_feature_distributions,
    plot_training_metrics,
)

__all__ = [
    # Version
    "__version__",
    # Config
    "BASE_DIR",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EPOCHS",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_MAX_HOURS",
    "FEATURE_NAMES",
    "LAB_ITEMIDS",
    "SEPSIS_ICD9_CODES",
    "VITAL_ITEMIDS",
    "map_itemid_to_feature",
    # Data processing
    "build_dataset",
    "load_admissions_features",
    "load_cached_dataset",
    "load_lab_events_features",
    "load_sepsis_labels",
    "load_vitals_features",
    "save_dataset",
    # Dataset
    "SepsisDataset",
    # Model
    "CNNLSTMModel",
    # Training
    "evaluate",
    "load_model",
    "save_model",
    "train_model",
    # Visualization
    "plot_confusion_matrix",
    "plot_dataset_overview",
    "plot_feature_distributions",
    "plot_training_metrics",
]
