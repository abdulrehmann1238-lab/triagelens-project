"""Tests for Phase 3: dataset loading, schema alignment, leakage check, and splits."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from triagelens.config import load_config
from triagelens.data.loader import (
    apply_clean_transformers,
    fit_clean_transformers,
    load_and_clean_dataset,
    run_leakage_checks,
)
from triagelens.data.split import stratified_train_val_test_split
from triagelens.features.schema import FeatureSchema, align_features_to_schema


def test_clamp_dataset_loads_aligns_and_drops_non_reproducible(tmp_path: Path) -> None:
    cfg = load_config()
    assert cfg.paths.raw_data.exists(), "Expected ClaMP_Integrated-5184.csv in data/raw/"

    X, y, schema, audit = load_and_clean_dataset(cfg.paths.raw_data, cfg, save_column_report=True)

    # Column report generated
    col_report = cfg.paths.reports_dir / "dataset_columns.txt"
    assert col_report.exists()
    assert "DROPPED" in col_report.read_text(encoding="utf-8")

    # External PEiD columns MUST be dropped
    assert "packer" in schema.dropped_columns
    assert "packer_type" in schema.dropped_columns
    assert "packer" not in schema.selected_features
    assert "packer_type" not in schema.selected_features

    # Should retain a healthy reproducible feature set (> 50 features from ClaMP)
    assert len(schema.selected_features) >= 50
    assert set(y.unique().tolist()) == {0, 1}
    assert audit.duplicates_removed >= 0

    # Ablation group detection: header and sections_entropy available; imports/strings unavailable
    assert "header" in schema.available_groups
    assert "sections_entropy" in schema.available_groups
    assert "imports" in schema.unavailable_groups
    assert "strings" in schema.unavailable_groups

    # Save and reload schema round-trip
    schema_path = tmp_path / "feature_schema.json"
    schema.save(schema_path)
    loaded = FeatureSchema.load(schema_path)
    assert loaded.selected_features == schema.selected_features

    # Stratified split + leakage check
    splits = stratified_train_val_test_split(X, y, random_seed=42)
    assert len(splits.X_train) + len(splits.X_val) + len(splits.X_test) == len(X)
    fit_clean_transformers(splits.X_train, schema)
    X_tr = apply_clean_transformers(splits.X_train, schema)
    X_te = apply_clean_transformers(splits.X_test, schema)
    assert not X_tr.isna().any().any()
    assert not X_te.isna().any().any()

    perf_warnings, near_dups = run_leakage_checks(X_tr, splits.y_train, X_te)
    assert isinstance(perf_warnings, list)
    assert isinstance(near_dups, int)


def test_align_features_to_schema_fills_missing_with_zero_and_warns() -> None:
    schema = FeatureSchema(
        selected_features=["NumberOfSections", "E_file", "SizeOfCode"],
        label_column="class",
        clip_bounds={"NumberOfSections": [1.0, 20.0], "E_file": [0.0, 8.0]},
    )
    partial = {"NumberOfSections": 5.0, "E_file": 6.4}  # SizeOfCode missing
    aligned_df, warnings = align_features_to_schema(partial, schema)

    assert list(aligned_df.columns) == ["NumberOfSections", "E_file", "SizeOfCode"]
    assert aligned_df.iloc[0]["SizeOfCode"] == 0.0
    assert aligned_df.iloc[0]["NumberOfSections"] == 5.0
    assert len(warnings) == 1
    assert "SizeOfCode" in warnings[0]
