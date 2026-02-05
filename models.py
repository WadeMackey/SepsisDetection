"""Neural network models for Sepsis Detection.

This module contains the CNN-LSTM architecture for sepsis
classification from time-series EHR data.
"""

import torch
import torch.nn as nn

from .config import (
    DEFAULT_CNN_KERNEL_SIZE,
    DEFAULT_CNN_OUT_CHANNELS,
    DEFAULT_DROPOUT,
    DEFAULT_LSTM_HIDDEN_SIZE,
    DEFAULT_NUM_FEATURES,
    DEFAULT_NUM_LAYERS,
)


class CNNLSTMModel(nn.Module):
    """CNN-LSTM model for sepsis detection.

    This model combines a 1D CNN for local feature extraction with
    an LSTM for temporal sequence modeling, followed by a binary
    classification head.

    Architecture:
        1. Conv1d: Extract local patterns from time-series
        2. ReLU + Dropout: Non-linearity and regularization
        3. LSTM: Capture temporal dependencies
        4. Linear + Sigmoid: Binary classification

    Attributes:
        conv1: 1D convolutional layer.
        relu: ReLU activation.
        dropout: Dropout layer.
        lstm: LSTM layer.
        fc: Fully connected output layer.
        sigmoid: Sigmoid activation for binary classification.
    """

    def __init__(
        self,
        num_features: int = DEFAULT_NUM_FEATURES,
        cnn_out_channels: int = DEFAULT_CNN_OUT_CHANNELS,
        cnn_kernel_size: int = DEFAULT_CNN_KERNEL_SIZE,
        lstm_hidden_size: int = DEFAULT_LSTM_HIDDEN_SIZE,
        num_layers: int = DEFAULT_NUM_LAYERS,
        dropout: float = DEFAULT_DROPOUT,
    ) -> None:
        """Initialize the CNN-LSTM model.

        Args:
            num_features: Number of input features per time step.
            cnn_out_channels: Number of CNN output channels.
            cnn_kernel_size: Size of the CNN kernel.
            lstm_hidden_size: LSTM hidden state size.
            num_layers: Number of LSTM layers.
            dropout: Dropout probability.
        """
        super().__init__()

        self.conv1 = nn.Conv1d(
            in_channels=num_features,
            out_channels=cnn_out_channels,
            kernel_size=cnn_kernel_size,
            padding=1,
        )
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=lstm_hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(lstm_hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Input tensor of shape (batch, seq_len, num_features).

        Returns:
            Output tensor of shape (batch, 1) with sigmoid probabilities.
        """
        # Permute for Conv1d: (batch, features, seq_len)
        x = x.permute(0, 2, 1)

        # CNN feature extraction
        x = self.conv1(x)
        x = self.relu(x)
        x = self.dropout(x)

        # Permute back for LSTM: (batch, seq_len, channels)
        x = x.permute(0, 2, 1)

        # LSTM sequence modeling
        x, _ = self.lstm(x)

        # Take the last hidden state
        out = x[:, -1, :]

        # Classification
        out = self.fc(out)
        out = self.sigmoid(out)

        return out
