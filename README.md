# Sepsis Detection

A CNN-LSTM deep learning model for early sepsis detection from ICU time-series data using the MIMIC-III clinical database.

## Overview

Sepsis is a serious medical condition that can occur during ICU stays. It is an improper bodily response to infections that can lead to tissue damage, organ damage, and even death. **Early detection and treatment of sepsis is critical**, as each hour of delayed treatment increases the risk of mortality.

This project implements a deep learning model that uses the patient's heart rate, mean arterial pressure, temperature, respiratory rate, white blood cell count, platelet count, and age to predict if the patient has sepsis.

## Tutorial Goals

This tutorial teaches you how to:

1. **Create a custom feature set** using sections of the MIMIC-III dataset
2. **Build and train a CNN/LSTM model** that learns and predicts using custom features
3. **Visualize and understand the results** of your sepsis detection model

### What You'll Learn

- **Data Engineering**: Extract and preprocess clinical time-series from raw MIMIC-III tables
- **Feature Engineering**: Create meaningful features from vitals and lab values
- **Deep Learning**: Build a hybrid CNN-LSTM architecture for sequence classification
- **Model Training**: Train and evaluate binary classifiers with PyTorch
- **Visualization**: Interpret results through loss curves, accuracy plots, and data exploration

### Key Features

- **CNN-LSTM Architecture**: Combines 1D CNN for local feature extraction with LSTM for temporal sequence modeling
- **MIMIC-III Integration**: Built-in data loaders for the MIMIC-III clinical database
- **Hourly Time-Series**: Processes up to 48 hours of ICU data per admission
- **ICD-9 Based Labels**: Uses diagnosis codes (99591, 99592) for ground truth sepsis labels
- **Visualization Tools**: Dataset exploration and training metrics plotting

### Clinical Features

The model uses 7 features extracted from MIMIC-III:

| Feature | Source | ITEMIDs |
|---------|--------|---------|
| Heart Rate (HR) | CHARTEVENTS | 220045 |
| Mean Arterial Pressure (MAP) | CHARTEVENTS | 220181, 51 |
| Temperature | CHARTEVENTS | 223761, 678 |
| Respiratory Rate (RR) | CHARTEVENTS | 220210 |
| White Blood Cell Count (WBC) | LABEVENTS | 51300 |
| Platelet Count | LABEVENTS | 51265 |
| Approximate Age | PATIENTS/ADMISSIONS | - |

### Why These Features?

These features are clinically relevant indicators of sepsis:

- **Heart Rate**: Tachycardia (elevated HR) is a common sepsis indicator
- **Mean Arterial Pressure**: Hypotension (low MAP) indicates septic shock
- **Temperature**: Fever or hypothermia can signal infection
- **Respiratory Rate**: Tachypnea (rapid breathing) is part of SIRS criteria
- **WBC Count**: Leukocytosis or leukopenia indicates immune response
- **Platelet Count**: Thrombocytopenia is associated with sepsis severity
- **Age**: Older patients have higher sepsis mortality risk

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd SLT

# Install dependencies
pip install torch numpy pandas scikit-learn matplotlib
```

### Requirements

- Python 3.10+
- PyTorch 1.9+
- pandas
- numpy
- scikit-learn
- matplotlib
- MIMIC-III dataset access (requires PhysioNet credentialing)

## Quick Start

### Training

```bash
# Train with default settings (5 epochs)
python -m sepsis_detection

# Train with custom parameters
python -m sepsis_detection --epochs 10 --lr 0.0005 --batch-size 64

# Rebuild dataset from raw MIMIC-III files
python -m sepsis_detection --rebuild

# Skip visualization plots
python -m sepsis_detection --no-viz
```

### Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--epochs` | 5 | Number of training epochs |
| `--lr` | 0.001 | Learning rate |
| `--batch-size` | 32 | Training batch size |
| `--max-hours` | 48 | Maximum hours from admission |
| `--rebuild` | False | Force rebuild of dataset cache |
| `--no-viz` | False | Skip visualization plots |
| `--data-dir` | . | Directory containing MIMIC-III files |

### Python API

```python
from sepsis_detection import (
    CNNLSTMModel,
    SepsisDataset,
    build_dataset,
    train_model,
    plot_training_metrics,
)
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

# Build dataset from MIMIC-III
X, y, patient_ids = build_dataset('/path/to/mimic-iii', max_hours=48)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Create data loaders
train_loader = DataLoader(SepsisDataset(X_train, y_train), batch_size=32)
test_loader = DataLoader(SepsisDataset(X_test, y_test), batch_size=32)

# Initialize and train model
model = CNNLSTMModel(num_features=7)
train_losses, val_losses, val_accs = train_model(
    model, train_loader, test_loader,
    epochs=10, device='cuda'
)

# Plot results
plot_training_metrics(train_losses, val_losses, val_accs)
```

## Architecture

```
Input: (batch, 49, 7)  # 49 hours, 7 features
    │
    ▼
┌─────────────────────────┐
│  Permute (batch, 7, 49) │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Conv1d(7 → 16, k=3)    │
│  + ReLU + Dropout(0.2)  │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Permute (batch, 49, 16)│
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  LSTM(16 → 32)          │
│  batch_first=True       │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Last Hidden State      │
│  Linear(32 → 1)         │
│  + Sigmoid              │
└─────────────────────────┘
    │
    ▼
Output: (batch, 1)  # Sepsis probability
```

## Project Structure

```
sepsis_detection/
├── __init__.py          # Package exports
├── __main__.py          # Entry point for python -m
├── config.py            # Constants and hyperparameters
├── data_processing.py   # MIMIC-III loading and preprocessing
├── dataset.py           # PyTorch Dataset class
├── models.py            # CNN-LSTM architecture
├── training.py          # Training and evaluation functions
├── visualization.py     # Plotting utilities
└── main.py              # CLI interface
```

## Data Requirements

The package expects MIMIC-III CSV files in the data directory:

```
SLT/
├── ADMISSIONS.csv.gz
├── PATIENTS.csv.gz
├── CHARTEVENTS.csv.gz
├── LABEVENTS.csv.gz
├── DIAGNOSES_ICD.csv.gz
└── sepsis_detection/
```

### Data Processing Pipeline

1. **Load Admissions**: Extract patient demographics and admission times
2. **Load Vitals**: Filter CHARTEVENTS for relevant ITEMIDs
3. **Load Labs**: Filter LABEVENTS for WBC and platelet counts
4. **Load Labels**: Identify sepsis cases from ICD-9 diagnosis codes
5. **Build Sequences**: Create fixed-length hourly time-series per admission
6. **Handle Missing Data**: Forward-fill, backward-fill, then zero-fill

## Configuration

Key hyperparameters in `config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DEFAULT_MAX_HOURS` | 48 | Hours of data per admission |
| `DEFAULT_NUM_FEATURES` | 7 | Input features per time step |
| `DEFAULT_CNN_OUT_CHANNELS` | 16 | CNN filter count |
| `DEFAULT_LSTM_HIDDEN_SIZE` | 32 | LSTM hidden dimension |
| `DEFAULT_DROPOUT` | 0.2 | Dropout probability |
| `DEFAULT_BATCH_SIZE` | 32 | Training batch size |
| `DEFAULT_LEARNING_RATE` | 0.001 | Adam learning rate |

## Sepsis ICD-9 Codes

The model uses the following ICD-9 codes to identify sepsis cases:

- **99591**: Sepsis (systemic inflammatory response syndrome due to infectious process)
- **99592**: Severe sepsis

## Evaluation Metrics

The model outputs:
- **Training Loss**: Binary cross-entropy loss on training set
- **Validation Loss**: Binary cross-entropy loss on validation set
- **Validation Accuracy**: Classification accuracy on validation set
- **Test Accuracy**: Final accuracy on held-out test set

## Future Improvements

- Add additional clinical features (medications, procedures)
- Implement attention mechanisms for interpretability
- Add class weighting for imbalanced data
- Support for real-time prediction streaming
- Integration with clinical decision support systems

## License

This project is for research and educational purposes. MIMIC-III data access requires PhysioNet credentialing and adherence to the MIMIC-III data use agreement.

## References

- Johnson, A., et al. (2016). MIMIC-III, a freely accessible critical care database. Scientific Data.
- Singer, M., et al. (2016). The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). JAMA.
