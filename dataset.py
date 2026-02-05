"""PyTorch Dataset for Sepsis Detection.

This module provides the SepsisDataset class for handling
preprocessed MIMIC-III data for sepsis classification.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class SepsisDataset(Dataset):
    """PyTorch Dataset for sepsis detection.

    This dataset handles preprocessed time-series data for binary
    sepsis classification.

    Attributes:
        data_X: Feature array of shape (n_samples, seq_len, n_features).
        data_y: Label array of shape (n_samples,).
    """

    def __init__(
        self,
        data_X: np.ndarray,
        data_y: np.ndarray,
    ) -> None:
        """Initialize the dataset.

        Args:
            data_X: Feature array.
            data_y: Label array.
        """
        self.data_X = data_X
        self.data_y = data_y

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.data_X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Get a single sample.

        Args:
            idx: Index of the sample to retrieve.

        Returns:
            Tuple of (features, label) as tensors.
        """
        X = self.data_X[idx]
        y = self.data_y[idx]

        return (
            torch.tensor(X, dtype=torch.float),
            torch.tensor(y, dtype=torch.float),
        )
