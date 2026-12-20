"""Dataset loading and deterministic train/validation/test splitting."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from credit_risk.config import TrainingConfig


def load_dataset(path: str | Path, target_column: str = "target") -> tuple[pd.DataFrame, pd.Series]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}. Download application_train.csv from the "
            "Home Credit Default Risk dataset and place it under data/."
        )

    frame = pd.read_csv(path)
    frame.columns = frame.columns.str.strip().str.lower()
    target_column = target_column.lower()
    if target_column not in frame.columns:
        raise ValueError(f"Required target column '{target_column}' was not found.")
    if frame[target_column].isna().any():
        raise ValueError("Target column contains missing values.")

    y = frame.pop(target_column).astype("int8")
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target must contain both binary classes 0 and 1.")
    return frame, y


def split_dataset(
    X: pd.DataFrame, y: pd.Series, config: TrainingConfig
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create stratified 64/16/20 train/validation/test partitions by default."""
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=config.test_size, random_state=config.random_state, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=config.validation_size,
        random_state=config.random_state,
        stratify=y_dev,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
