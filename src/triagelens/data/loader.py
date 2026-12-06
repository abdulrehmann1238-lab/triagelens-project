"""Dataset loading, column inspection, cleaning, and leakage diagnostics."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from triagelens.config import AppConfig
from triagelens.features.schema import FeatureSchema, build_feature_schema

logger = logging.getLogger(__name__)

# Candidate label column names in priority order (case-insensitive match)
LABEL_CANDIDATES = ("class", "label", "malware", "is_malware", "target", "legitimate")

# Columns that indicate a true timestamp or malware family (for time/group split support)
TIMESTAMP_CANDIDATES = ("timestamp", "timedatestamp", "compile_time", "first_seen", "date")
FAMILY_CANDIDATES = ("family", "malware_family", "group", "cluster", "avclass")


@dataclass
class DatasetAudit:
    """Summary of dataset inspection, cleaning, and potential leakage checks."""

    dataset_path: str
    raw_rows: int
    raw_columns: int
    label_column: str
    label_inverted: bool
    duplicates_removed: int
    clean_rows: int
    class_counts: dict[str, int]
    selected_feature_count: int
    dropped_columns: dict[str, str]
    has_timestamp_column: bool
    has_family_column: bool
    split_limitation_note: str
    perfect_feature_warnings: list[dict[str, Any]] = field(default_factory=list)
    near_duplicate_cross_split_count: int = 0


def detect_label_column(df: pd.DataFrame) -> tuple[str, bool]:
    """Detect the binary label column and whether its semantics are inverted.

    Returns:
        ``(column_name, is_inverted)`` where ``is_inverted=True`` for columns like
        ``legitimate`` (where 1 means benign and 0 means malicious) so labels are
        always normalized to ``0 = benign, 1 = malicious``.
    """
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in LABEL_CANDIDATES:
        if cand in lower_map:
            col = lower_map[cand]
            return col, (cand == "legitimate")
    raise ValueError(
        f"Could not detect a binary label column among {list(df.columns)}. "
        f"Expected one of: {', '.join(LABEL_CANDIDATES)}."
    )


def normalize_binary_labels(series: pd.Series, inverted: bool = False) -> pd.Series:
    """Normalize labels to integer ``0 = benign``, ``1 = malicious``."""
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        if vals.isna().any():
            raise ValueError("Label column contains NaN values after numeric conversion.")
        unique = set(vals.astype(int).unique().tolist())
        if not unique.issubset({0, 1}):
            raise ValueError(f"Expected binary labels {{0, 1}}, found {sorted(unique)}.")
        norm = vals.astype(int)
    else:
        mapped = (
            series.astype(str)
            .str.strip()
            .str.lower()
            .map(
                {
                    "0": 0,
                    "benign": 0,
                    "goodware": 0,
                    "legitimate": 0,
                    "clean": 0,
                    "1": 1,
                    "malware": 1,
                    "malicious": 1,
                    "infected": 1,
                }
            )
        )
        if mapped.isna().any():
            bad = series[mapped.isna()].unique().tolist()[:5]
            raise ValueError(f"Unrecognized string labels in target column: {bad}")
        norm = mapped.astype(int)

    if inverted:
        norm = 1 - norm
    return norm


def write_dataset_columns_report(
    df: pd.DataFrame,
    schema: FeatureSchema,
    output_path: Path,
) -> Path:
    """Save a detailed inspection report of all dataset columns to ``dataset_columns.txt``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "TriageLens Dataset Column Inspection Report",
        "=" * 78,
        f"Rows: {len(df)} | Total Columns: {len(df.columns)}",
        f"Detected Label Column: {schema.label_column}",
        f"Selected Reproducible Features: {len(schema.selected_features)}",
        f"Dropped Columns: {len(schema.dropped_columns)}",
        "",
        f"{'Column':30s} {'Dtype':10s} {'Nulls':6s} {'Uniq':6s} {'Status':10s} Notes",
        "-" * 100,
    ]

    selected_set = set(schema.selected_features)
    for col in df.columns:
        dtype_str = str(df[col].dtype)[:10]
        nulls = int(df[col].isna().sum())
        nuniq = int(df[col].nunique(dropna=True))
        if col == schema.label_column:
            status = "LABEL"
            note = "Target binary label (normalized to 0=benign, 1=malicious)"
        elif col in selected_set:
            status = "KEPT"
            note = "Reproducible by live pefile extractor"
        else:
            status = "DROPPED"
            note = schema.dropped_columns.get(col, "Excluded")
        lines.append(f"{col:30s} {dtype_str:10s} {nulls:6d} {nuniq:6d} {status:10s} {note}")

    lines.append("")
    lines.append("Feature Group Availability for Ablation:")
    for grp, feats in schema.available_groups.items():
        lines.append(f"  [AVAILABLE]   {grp}: {len(feats)} features")
    for grp, reason in schema.unavailable_groups.items():
        lines.append(f"  [UNAVAILABLE] {grp}: {reason}")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote dataset column report to %s", output_path)
    return output_path


def load_and_clean_dataset(
    csv_path: Path | str,
    cfg: AppConfig,
    save_column_report: bool = True,
) -> tuple[pd.DataFrame, pd.Series, FeatureSchema, DatasetAudit]:
    """Load, inspect, align, deduplicate, and clean a tabular PE malware dataset.

    Note: Outlier clipping bounds and missing-value medians are NOT fitted on the
    full dataset here; they are fitted on the *training split only* in Phase 4 to
    prevent data leakage into validation/test splits.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset CSV not found at {path}. See data/README_DATA.md for placement instructions."
        )

    raw_df = pd.read_csv(path)
    raw_rows, raw_cols = raw_df.shape
    logger.info("Loaded raw dataset %s: %d rows x %d columns.", path.name, raw_rows, raw_cols)

    label_col, is_inverted = detect_label_column(raw_df)
    schema = build_feature_schema(raw_df, label_column=label_col, drop_constant=True)

    if save_column_report:
        write_dataset_columns_report(
            raw_df,
            schema,
            cfg.paths.reports_dir / "dataset_columns.txt",
        )

    # Check if true timestamp or family columns exist for time/group splits
    lower_cols = {c.lower(): c for c in raw_df.columns}
    has_ts = any(c in lower_cols for c in TIMESTAMP_CANDIDATES)
    has_fam = any(c in lower_cols for c in FAMILY_CANDIDATES)
    if not has_ts and not has_fam:
        split_note = (
            "Dataset does not include raw compile timestamps (only binary CreationYear validity) "
            "or malware family labels; therefore, only stratified random splitting (70/15/15) "
            "could be performed. Time-based and family-grouped splits are noted as a limitation."
        )
    else:
        split_note = "Dataset supports auxiliary time/group split evaluation."

    # Keep only reproducible features + normalized label
    y_all = normalize_binary_labels(raw_df[label_col], inverted=is_inverted)
    X_all = raw_df[schema.selected_features].apply(pd.to_numeric, errors="coerce")
    X_all = X_all.replace([np.inf, -np.inf], np.nan)

    combined = X_all.copy()
    combined["__label__"] = y_all.values

    # Deduplicate exact feature+label rows (and conflicting duplicates if any)
    before_dedup = len(combined)
    combined = combined.drop_duplicates().reset_index(drop=True)
    duplicates_removed = before_dedup - len(combined)
    if duplicates_removed > 0:
        logger.info("Removed %d exact duplicate rows (%d rows remaining).", duplicates_removed, len(combined))

    y_clean = combined.pop("__label__").astype(int)
    X_clean = combined.astype(np.float64)

    class_counts = {
        "benign_0": int((y_clean == 0).sum()),
        "malicious_1": int((y_clean == 1).sum()),
    }

    audit = DatasetAudit(
        dataset_path=str(path),
        raw_rows=raw_rows,
        raw_columns=raw_cols,
        label_column=label_col,
        label_inverted=is_inverted,
        duplicates_removed=duplicates_removed,
        clean_rows=len(X_clean),
        class_counts=class_counts,
        selected_feature_count=len(schema.selected_features),
        dropped_columns=dict(schema.dropped_columns),
        has_timestamp_column=has_ts,
        has_family_column=has_fam,
        split_limitation_note=split_note,
    )
    return X_clean, y_clean, schema, audit


def fit_clean_transformers(
    X_train: pd.DataFrame,
    schema: FeatureSchema,
    clip_low: float = 0.0,
    clip_high: float = 0.999,
) -> FeatureSchema:
    """Fit median imputation and quantile clipping bounds strictly on X_train."""
    medians: dict[str, float] = {}
    clip_bounds: dict[str, list[float]] = {}

    for col in schema.selected_features:
        s = X_train[col]
        med = float(s.median()) if s.notna().any() else 0.0
        medians[col] = med
        filled = s.fillna(med)
        lo = float(filled.quantile(clip_low))
        hi = float(filled.quantile(clip_high))
        if hi < lo:
            hi = lo
        clip_bounds[col] = [lo, hi]

    schema.fill_medians = medians
    schema.clip_bounds = clip_bounds
    return schema


def apply_clean_transformers(X: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Apply train-fitted medians and clipping bounds to any split (train/val/test)."""
    out = X[schema.selected_features].copy()
    for col in schema.selected_features:
        med = schema.fill_medians.get(col, 0.0)
        out[col] = out[col].fillna(med)
        if col in schema.clip_bounds:
            lo, hi = schema.clip_bounds[col]
            out[col] = out[col].clip(lower=lo, upper=hi)
    return out.astype(np.float64)


def run_leakage_checks(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    auc_threshold: float = 0.995,
    near_dup_cos_threshold: float = 0.9999,
) -> tuple[list[dict[str, Any]], int]:
    """Check for single-feature near-perfect predictors and train/test near-duplicates.

    Returns:
        ``(perfect_feature_warnings, near_duplicate_test_rows_count)``
    """
    perfect_warnings: list[dict[str, Any]] = []
    for col in X_train.columns:
        vals = X_train[col].to_numpy()
        if np.unique(vals).size <= 1:
            continue
        try:
            raw_auc = float(roc_auc_score(y_train, vals))
            sym_auc = max(raw_auc, 1.0 - raw_auc)
            if sym_auc >= auc_threshold:
                perfect_warnings.append(
                    {
                        "feature": col,
                        "single_feature_roc_auc": round(sym_auc, 5),
                        "note": "Single feature achieves near-perfect separation; inspect for dataset artifact.",
                    }
                )
        except ValueError:
            continue

    # Near-duplicate check across train/test using standardized cosine similarity
    # (fast vectorized matrix multiplication on standardized features)
    mu = X_train.mean(axis=0).to_numpy()
    sd = X_train.std(axis=0).replace(0, 1.0).to_numpy()
    tr_norm = (X_train.to_numpy() - mu) / sd
    te_norm = (X_test.to_numpy() - mu) / sd

    tr_len = np.linalg.norm(tr_norm, axis=1, keepdims=True)
    te_len = np.linalg.norm(te_norm, axis=1, keepdims=True)
    tr_unit = tr_norm / np.where(tr_len == 0, 1.0, tr_len)
    te_unit = te_norm / np.where(te_len == 0, 1.0, te_len)

    sim_matrix = te_unit @ tr_unit.T
    max_sim_per_test = sim_matrix.max(axis=1)
    near_dup_count = int((max_sim_per_test >= near_dup_cos_threshold).sum())

    if perfect_warnings:
        logger.warning("Leakage check flagged %d single-feature near-perfect predictor(s).", len(perfect_warnings))
    logger.info(
        "Cross-split near-duplicate check: %d / %d test rows have cosine similarity >= %.4f to a train row.",
        near_dup_count,
        len(X_test),
        near_dup_cos_threshold,
    )
    return perfect_warnings, near_dup_count
