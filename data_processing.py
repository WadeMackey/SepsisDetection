"""Data processing functions for Sepsis Detection.

This module contains functions for loading and processing MIMIC-III
clinical data for sepsis detection, including admissions, vitals,
lab events, and ICD-9 diagnosis codes.
"""

import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_CHUNK_SIZE_CHART,
    DEFAULT_CHUNK_SIZE_LAB,
    DEFAULT_MAX_HOURS,
    FEATURE_NAMES,
    LAB_ITEMIDS,
    SEPSIS_ICD9_CODES,
    VITAL_ITEMIDS,
    map_itemid_to_feature,
)


def load_admissions_features(base_dir: str | Path) -> pd.DataFrame:
    """Load and compute basic admission features including approximate age.

    Args:
        base_dir: Path to directory containing ADMISSIONS.csv.gz and
            PATIENTS.csv.gz files.

    Returns:
        DataFrame with columns: SUBJECT_ID, HADM_ID, ADMITTIME, approx_age.
    """
    admissions_path = os.path.join(base_dir, "ADMISSIONS.csv.gz")
    patients_path = os.path.join(base_dir, "PATIENTS.csv.gz")

    df_adm = pd.read_csv(
        admissions_path,
        compression="gzip",
        usecols=["SUBJECT_ID", "HADM_ID", "ADMITTIME"],
    )
    df_pat = pd.read_csv(
        patients_path,
        compression="gzip",
        usecols=["SUBJECT_ID", "DOB"],
    )

    df_merged = pd.merge(df_adm, df_pat, on="SUBJECT_ID", how="inner")

    df_merged["ADMITTIME"] = pd.to_datetime(df_merged["ADMITTIME"])
    df_merged["DOB"] = pd.to_datetime(df_merged["DOB"])
    df_merged["approx_age"] = (
        df_merged["ADMITTIME"].dt.year - df_merged["DOB"].dt.year
    )
    # Cap age at 90 for privacy (standard MIMIC practice)
    df_merged.loc[df_merged["approx_age"] > 89, "approx_age"] = 90

    return df_merged[["SUBJECT_ID", "HADM_ID", "ADMITTIME", "approx_age"]]


def load_vitals_features(
    base_dir: str | Path,
    item_ids: Optional[list[int]] = None,
    chunksize: int = DEFAULT_CHUNK_SIZE_CHART,
) -> pd.DataFrame:
    """Load vital signs from CHARTEVENTS table.

    Args:
        base_dir: Path to directory containing CHARTEVENTS.csv.gz.
        item_ids: List of ITEMID values to filter. Defaults to VITAL_ITEMIDS.
        chunksize: Number of rows to read per chunk for memory efficiency.

    Returns:
        DataFrame with vital sign measurements.
    """
    if item_ids is None:
        item_ids = VITAL_ITEMIDS

    chart_path = os.path.join(base_dir, "CHARTEVENTS.csv.gz")
    vital_rows = []
    usecols = [
        "ROW_ID",
        "SUBJECT_ID",
        "HADM_ID",
        "ITEMID",
        "CHARTTIME",
        "VALUENUM",
    ]

    for chunk in pd.read_csv(
        chart_path, compression="gzip", usecols=usecols, chunksize=chunksize
    ):
        chunk = chunk[chunk["ITEMID"].isin(item_ids)]
        chunk = chunk[chunk["VALUENUM"].notna()]
        vital_rows.append(chunk)
        print(f"Loaded CHARTEVENTS chunk with shape: {chunk.shape}")

    df_vitals = pd.concat(vital_rows, ignore_index=True)
    df_vitals["CHARTTIME"] = pd.to_datetime(df_vitals["CHARTTIME"])

    return df_vitals


def load_lab_events_features(
    base_dir: str | Path,
    lab_item_ids: Optional[list[int]] = None,
    chunksize: int = DEFAULT_CHUNK_SIZE_LAB,
) -> pd.DataFrame:
    """Load lab results from LABEVENTS table.

    Args:
        base_dir: Path to directory containing LABEVENTS.csv.gz.
        lab_item_ids: List of ITEMID values to filter. Defaults to LAB_ITEMIDS.
        chunksize: Number of rows to read per chunk for memory efficiency.

    Returns:
        DataFrame with lab event measurements.
    """
    if lab_item_ids is None:
        lab_item_ids = LAB_ITEMIDS

    labs_path = os.path.join(base_dir, "LABEVENTS.csv.gz")
    lab_rows = []
    usecols = [
        "ROW_ID",
        "SUBJECT_ID",
        "HADM_ID",
        "ITEMID",
        "CHARTTIME",
        "VALUENUM",
    ]

    for chunk in pd.read_csv(
        labs_path, compression="gzip", usecols=usecols, chunksize=chunksize
    ):
        chunk = chunk[chunk["ITEMID"].isin(lab_item_ids)]
        chunk = chunk[chunk["VALUENUM"].notna()]
        lab_rows.append(chunk)
        print(f"Loaded LABEVENTS chunk with shape: {chunk.shape}")

    df_labs = pd.concat(lab_rows, ignore_index=True)
    df_labs["CHARTTIME"] = pd.to_datetime(df_labs["CHARTTIME"])

    return df_labs


def load_sepsis_labels(
    base_dir: str | Path,
    icd_codes: Optional[list[str]] = None,
) -> dict[tuple[int, int], int]:
    """Load sepsis labels from ICD-9 diagnosis codes.

    Args:
        base_dir: Path to directory containing DIAGNOSES_ICD.csv.gz.
        icd_codes: List of ICD-9 codes indicating sepsis.
            Defaults to SEPSIS_ICD9_CODES.

    Returns:
        Dictionary mapping (SUBJECT_ID, HADM_ID) tuples to label (1 for sepsis).
    """
    if icd_codes is None:
        icd_codes = SEPSIS_ICD9_CODES

    diag_path = os.path.join(base_dir, "DIAGNOSES_ICD.csv.gz")
    usecols = ["SUBJECT_ID", "HADM_ID", "ICD9_CODE"]

    df_diag = pd.read_csv(diag_path, compression="gzip", usecols=usecols)
    df_diag["ICD9_CODE"] = df_diag["ICD9_CODE"].astype(str).str.strip()

    df_sepsis = df_diag[df_diag["ICD9_CODE"].isin(icd_codes)]

    sepsis_labels = {
        (row["SUBJECT_ID"], row["HADM_ID"]): 1
        for _, row in df_sepsis.iterrows()
    }
    print(f"Loaded sepsis labels for {len(sepsis_labels)} admissions.")

    return sepsis_labels


def build_dataset(
    base_dir: str | Path,
    max_hours: int = DEFAULT_MAX_HOURS,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Build the complete sepsis detection dataset from MIMIC-III.

    This function loads all required data, processes it into fixed-length
    hourly sequences, and assigns sepsis labels based on ICD-9 codes.

    Args:
        base_dir: Path to directory containing MIMIC-III CSV files.
        max_hours: Maximum hours from admission to include in sequences.

    Returns:
        Tuple of (X, y, patient_ids) where:
            - X: Feature array of shape (n_admissions, max_hours+1, n_features)
            - y: Label array of shape (n_admissions,)
            - patient_ids: List of (SUBJECT_ID, HADM_ID) tuples
    """
    print("Getting admissions data!")
    df_admissions = load_admissions_features(base_dir)

    print("Getting vital signs data!")
    df_vitals = load_vitals_features(base_dir)

    print("Getting lab events data!")
    df_labs = load_lab_events_features(base_dir)

    sepsis_labels = load_sepsis_labels(base_dir)

    # Combine vitals and labs
    df_vitals["source"] = "vital"
    df_labs["source"] = "lab"
    df_all = pd.concat([df_vitals, df_labs], ignore_index=True)

    # Map ITEMIDs to standardized feature names
    df_all["feature_name"] = df_all["ITEMID"].apply(map_itemid_to_feature)

    # Merge with admissions to get admission time and age
    df_merged = pd.merge(
        df_all, df_admissions, on=["SUBJECT_ID", "HADM_ID"], how="inner"
    )

    # Calculate hours from admission
    df_merged["hours_from_admit"] = (
        df_merged["CHARTTIME"] - df_merged["ADMITTIME"]
    ) / pd.Timedelta("1 hour")

    # Filter to valid time window
    df_merged = df_merged[
        (df_merged["hours_from_admit"] >= 0)
        & (df_merged["hours_from_admit"] <= max_hours)
    ]
    df_merged["hour"] = df_merged["hours_from_admit"].astype(int)

    # Pivot to create uniform hourly features
    uniform_data = df_merged.pivot_table(
        index=["SUBJECT_ID", "HADM_ID", "hour", "approx_age"],
        columns="feature_name",
        values="VALUENUM",
        aggfunc="mean",
    ).reset_index()

    # Handle missing data with forward/backward fill
    uniform_data = uniform_data.sort_values(
        by=["SUBJECT_ID", "HADM_ID", "hour"]
    )
    uniform_data = uniform_data.ffill()
    uniform_data = uniform_data.bfill()
    uniform_data = uniform_data.fillna(0)

    # Build fixed-length sequences for each admission
    sequences = []
    patient_ids = []
    labels = []

    for (subj, hadm), group_df in uniform_data.groupby(
        ["SUBJECT_ID", "HADM_ID"]
    ):
        group_df = group_df.sort_values("hour")
        seq = []

        for h in range(max_hours + 1):
            if h in group_df["hour"].values:
                row = group_df[group_df["hour"] == h]
                features = [
                    float(row["HR"].values[0]) if "HR" in row.columns else 0.0,
                    float(row["MAP"].values[0]) if "MAP" in row.columns else 0.0,
                    float(row["Temp"].values[0]) if "Temp" in row.columns else 0.0,
                    float(row["RR"].values[0]) if "RR" in row.columns else 0.0,
                    float(row["WBC"].values[0]) if "WBC" in row.columns else 0.0,
                    float(row["Platelets"].values[0])
                    if "Platelets" in row.columns
                    else 0.0,
                    float(row["approx_age"].values[0]),
                ]
            else:
                features = [0.0] * len(FEATURE_NAMES)
            seq.append(features)

        sequences.append(np.array(seq, dtype=np.float32))
        patient_ids.append((subj, hadm))

        # Assign sepsis label
        label = 1 if (subj, hadm) in sepsis_labels else 0
        labels.append(label)

    X = np.stack(sequences, axis=0)
    y = np.array(labels, dtype=np.int32)

    print(
        f"Final dataset: {X.shape[0]} admissions, "
        f"each with {X.shape[1]} time steps and {X.shape[2]} features."
    )

    return X, y, patient_ids


def save_dataset(
    X: np.ndarray,
    y: np.ndarray,
    patient_ids: list[tuple[int, int]],
    filename: str = "preprocessed_dataset.npz",
) -> None:
    """Save preprocessed dataset to disk.

    Args:
        X: Feature array.
        y: Label array.
        patient_ids: List of (SUBJECT_ID, HADM_ID) tuples.
        filename: Output filename.
    """
    np.savez_compressed(filename, X=X, y=y, patient_ids=patient_ids)
    print(f"Dataset saved to {filename}.")


def load_cached_dataset(
    filename: str = "preprocessed_dataset.npz",
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Load preprocessed dataset from disk.

    Args:
        filename: Input filename.

    Returns:
        Tuple of (X, y, patient_ids).
    """
    data = np.load(filename, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    patient_ids = data["patient_ids"]
    print(f"Loaded dataset from {filename}.")

    return X, y, patient_ids
