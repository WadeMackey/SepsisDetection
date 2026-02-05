"""Configuration constants for Sepsis Detection.

This module contains all configuration constants, hyperparameters,
and clinical item IDs used throughout the sepsis detection package.
"""

from pathlib import Path
from typing import Final

# Paths
BASE_DIR: Final[Path] = Path(__file__).parent.parent
DATASET_FILENAME: Final[str] = "preprocessed_dataset.npz"

# Clinical ITEMIDs for vitals
HEART_RATE_ITEMIDS: Final[list[int]] = [220045]
MAP_ITEMIDS: Final[list[int]] = [220181, 51]
TEMP_ITEMIDS: Final[list[int]] = [223761, 678]
RR_ITEMIDS: Final[list[int]] = [220210]

# Clinical ITEMIDs for labs
WBC_ITEMIDS: Final[list[int]] = [51300]
PLATELET_ITEMIDS: Final[list[int]] = [51265]

# Combined ITEMID lists
VITAL_ITEMIDS: Final[list[int]] = (
    HEART_RATE_ITEMIDS + MAP_ITEMIDS + TEMP_ITEMIDS + RR_ITEMIDS
)
LAB_ITEMIDS: Final[list[int]] = WBC_ITEMIDS + PLATELET_ITEMIDS

# Sepsis ICD-9 codes
SEPSIS_ICD9_CODES: Final[list[str]] = ["99591", "99592"]

# Feature names in order
FEATURE_NAMES: Final[list[str]] = [
    "HR",
    "MAP",
    "Temp",
    "RR",
    "WBC",
    "Platelets",
    "approx_age",
]

# Data processing defaults
DEFAULT_MAX_HOURS: Final[int] = 48
DEFAULT_CHUNK_SIZE_CHART: Final[int] = 10_000_000
DEFAULT_CHUNK_SIZE_LAB: Final[int] = 5_000_000

# Model hyperparameters
DEFAULT_NUM_FEATURES: Final[int] = 7
DEFAULT_CNN_OUT_CHANNELS: Final[int] = 16
DEFAULT_CNN_KERNEL_SIZE: Final[int] = 3
DEFAULT_LSTM_HIDDEN_SIZE: Final[int] = 32
DEFAULT_NUM_LAYERS: Final[int] = 1
DEFAULT_DROPOUT: Final[float] = 0.2

# Training hyperparameters
DEFAULT_BATCH_SIZE: Final[int] = 32
DEFAULT_LEARNING_RATE: Final[float] = 1e-3
DEFAULT_EPOCHS: Final[int] = 5
DEFAULT_TEST_SIZE: Final[float] = 0.3
DEFAULT_VAL_SIZE: Final[float] = 0.5
RANDOM_STATE: Final[int] = 42


def map_itemid_to_feature(itemid: int) -> str | None:
    """Map a MIMIC-III ITEMID to a standardized feature name.

    Args:
        itemid: The MIMIC-III ITEMID.

    Returns:
        Standardized feature name or None if not recognized.
    """
    if itemid in HEART_RATE_ITEMIDS:
        return "HR"
    elif itemid in MAP_ITEMIDS:
        return "MAP"
    elif itemid in TEMP_ITEMIDS:
        return "Temp"
    elif itemid in RR_ITEMIDS:
        return "RR"
    elif itemid in WBC_ITEMIDS:
        return "WBC"
    elif itemid in PLATELET_ITEMIDS:
        return "Platelets"
    return None
