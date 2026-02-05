"""Training and evaluation functions for Sepsis Detection.

This module provides functions for training the CNN-LSTM model
and evaluating its performance on sepsis classification.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .config import DEFAULT_EPOCHS, DEFAULT_LEARNING_RATE


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: str | torch.device,
) -> tuple[float, float]:
    """Evaluate model on a dataset.

    Args:
        model: The model to evaluate.
        data_loader: DataLoader for the evaluation set.
        criterion: Loss function.
        device: Device to evaluate on.

    Returns:
        Tuple of (average_loss, accuracy).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).unsqueeze(1)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            preds = (outputs >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = running_loss / len(data_loader)
    accuracy = correct / total

    return avg_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = DEFAULT_EPOCHS,
    lr: float = DEFAULT_LEARNING_RATE,
    device: str | torch.device = "cpu",
) -> tuple[list[float], list[float], list[float]]:
    """Train the sepsis detection model.

    Args:
        model: The model to train.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        epochs: Number of training epochs.
        lr: Learning rate.
        device: Device to train on ('cuda' or 'cpu').

    Returns:
        Tuple of (train_losses, val_losses, val_accuracies) lists.
    """
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.to(device)

    train_losses: list[float] = []
    val_losses: list[float] = []
    val_accuracies: list[float] = []

    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)

        # Validation phase
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch {epoch + 1}/{epochs} - "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {val_loss:.4f}, "
            f"Val Acc: {val_acc:.4f}"
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)

    print("Model is done training")

    return train_losses, val_losses, val_accuracies


def save_model(
    model: nn.Module,
    path: str,
    epoch: int | None = None,
    val_acc: float | None = None,
) -> None:
    """Save model checkpoint to disk.

    Args:
        model: The model to save.
        path: Path to save the checkpoint.
        epoch: Optional epoch number.
        val_acc: Optional validation accuracy.
    """
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "val_acc": val_acc,
    }
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")


def load_model(
    model: nn.Module,
    path: str,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, int | None, float | None]:
    """Load model checkpoint from disk.

    Args:
        model: Model instance to load weights into.
        path: Path to the checkpoint file.
        device: Device to load the model on.

    Returns:
        Tuple of (model, epoch, val_acc).
    """
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint.get("epoch"), checkpoint.get("val_acc")
