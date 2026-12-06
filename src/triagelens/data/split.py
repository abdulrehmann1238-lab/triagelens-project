"""Stratified train/validation/test splitting utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


@dataclass
class DatasetSplits:
    """Stratified train, validation, and held-out test splits."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> DatasetSplits:
    """Split dataset into stratified train / validation / test sets (default 70/15/15).

    The held-out test split is reserved exclusively for final evaluation.
    """
    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total:.4f}.")

    holdout_ratio = val_ratio + test_ratio
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=holdout_ratio,
        stratify=y,
        random_state=random_seed,
    )

    relative_test = test_ratio / holdout_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        stratify=y_temp,
        random_state=random_seed,
    )

    logger.info(
        "Stratified splits created (seed=%d): train=%d, val=%d, test=%d.",
        random_seed,
        len(X_train),
        len(X_val),
        len(X_test),
    )
    return DatasetSplits(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def save_splits(splits: DatasetSplits, output_dir: Path, label_name: str = "class") -> None:
    """Persist processed train/val/test CSV splits to ``data/processed/``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for split_name, X_df, y_s in (
        ("train", splits.X_train, splits.y_train),
        ("val", splits.X_val, splits.y_val),
        ("test", splits.X_test, splits.y_test),
    ):
        df = X_df.copy()
        df[label_name] = y_s.values
        df.to_csv(output_dir / f"{split_name}.csv", index=False)
    logger.info("Saved processed train/val/test CSVs to %s", output_dir)
