"""Feature schema alignment between tabular training datasets and live PE extraction.

Guarantees that the ML model is trained *strictly* on columns reproducible by
``pe_features.py``, logs every dropped column with a clear reason, persists
``models/feature_schema.json``, and aligns live feature vectors at inference time
(filling any missing feature with 0.0 and recording a warning).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Complete catalog of features produced by pe_features.py, organized by semantic group.
# This mapping drives both live/dataset alignment and feature-group ablation studies.
REPRODUCIBLE_FEATURE_GROUPS: dict[str, list[str]] = {
    "header": [
        # DOS Header
        "e_cblp",
        "e_cp",
        "e_cparhdr",
        "e_maxalloc",
        "e_sp",
        "e_lfanew",
        # COFF File Header
        "NumberOfSections",
        "CreationYear",
        *(f"FH_char{i}" for i in range(15)),
        # Optional Header
        "MajorLinkerVersion",
        "MinorLinkerVersion",
        "SizeOfCode",
        "SizeOfInitializedData",
        "SizeOfUninitializedData",
        "AddressOfEntryPoint",
        "BaseOfCode",
        "BaseOfData",
        "ImageBase",
        "SectionAlignment",
        "FileAlignment",
        "MajorOperatingSystemVersion",
        "MinorOperatingSystemVersion",
        "MajorImageVersion",
        "MinorImageVersion",
        "MajorSubsystemVersion",
        "MinorSubsystemVersion",
        "SizeOfImage",
        "SizeOfHeaders",
        "CheckSum",
        "Subsystem",
        *(f"OH_DLLchar{i}" for i in range(11)),
        "SizeOfStackReserve",
        "SizeOfStackCommit",
        "SizeOfHeapReserve",
        "SizeOfHeapCommit",
        "LoaderFlags",
        # Extended raw header fields (supported if a dataset contains them)
        "raw_image_base",
        "raw_size_of_image",
        "raw_size_of_headers",
        "raw_characteristics",
        "raw_dll_characteristics",
        "machine",
        "timestamp",
        "checksum_mismatch",
    ],
    "sections_entropy": [
        # ClaMP derived section/file/resource features
        "sus_sections",
        "non_sus_sections",
        "E_text",
        "E_data",
        "filesize",
        "E_file",
        "fileinfo",
        # Extended section/resource/file stats
        "section_entropy_min",
        "section_entropy_mean",
        "section_entropy_max",
        "rwx_section_count",
        "unusual_section_name_count",
        "raw_to_virtual_size_ratio",
        "ep_in_first_section",
        "ep_in_last_section",
        "resource_count",
        "resource_entropy_mean",
        "has_embedded_pe_in_resources",
        *(f"byte_hist_bin_{i}" for i in range(16)),
    ],
    "imports": [
        "imported_dll_count",
        "imported_function_count",
        "export_count",
        "api_network_count",
        "api_injection_count",
        "api_registry_count",
        "api_file_count",
        "api_crypto_count",
        "api_antidebug_count",
    ],
    "strings": [
        "ascii_string_count",
        "strings_to_size_ratio",
        "url_string_count",
        "ip_string_count",
        "registry_string_count",
        "executable_string_count",
    ],
}

ALL_REPRODUCIBLE_FEATURES: frozenset[str] = frozenset(
    feat for feats in REPRODUCIBLE_FEATURE_GROUPS.values() for feat in feats
)

# Known external-tool or metadata columns that must never be used as model features.
KNOWN_NON_REPRODUCIBLE_REASONS: dict[str, str] = {
    "packer": "Derived from external PEiD signature database in ClaMP; not replicated by pefile.",
    "packer_type": "Categorical PEiD signature label from external tool; not reproducible statically without PEiD.",
    "md5": "Cryptographic identifier (would cause memorization/leakage).",
    "sha256": "Cryptographic identifier (would cause memorization/leakage).",
    "sha1": "Cryptographic identifier (would cause memorization/leakage).",
    "name": "Filename metadata (not a generalizable PE structural feature).",
    "filename": "Filename metadata (not a generalizable PE structural feature).",
}


@dataclass
class FeatureSchema:
    """Persisted schema linking training columns to live PE extraction."""

    selected_features: list[str]
    label_column: str
    dropped_columns: dict[str, str] = field(default_factory=dict)
    available_groups: dict[str, list[str]] = field(default_factory=dict)
    unavailable_groups: dict[str, str] = field(default_factory=dict)
    clip_bounds: dict[str, list[float]] = field(default_factory=dict)
    fill_medians: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_features": self.selected_features,
            "label_column": self.label_column,
            "num_features": len(self.selected_features),
            "dropped_columns": self.dropped_columns,
            "available_groups": self.available_groups,
            "unavailable_groups": self.unavailable_groups,
            "clip_bounds": self.clip_bounds,
            "fill_medians": self.fill_medians,
        }

    def save(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved feature schema (%d features) to %s", len(self.selected_features), out)
        return out

    @classmethod
    def load(cls, path: Path | str) -> "FeatureSchema":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            selected_features=list(data["selected_features"]),
            label_column=str(data.get("label_column", "class")),
            dropped_columns=dict(data.get("dropped_columns", {})),
            available_groups=dict(data.get("available_groups", {})),
            unavailable_groups=dict(data.get("unavailable_groups", {})),
            clip_bounds=dict(data.get("clip_bounds", {})),
            fill_medians=dict(data.get("fill_medians", {})),
        )


def build_feature_schema(
    df: pd.DataFrame,
    label_column: str,
    drop_constant: bool = True,
) -> FeatureSchema:
    """Intersect dataset columns with live-reproducible PE features and log drops.

    Args:
        df: Raw or cleaned dataset DataFrame.
        label_column: Detected target label column name.
        drop_constant: If True, drop zero-variance columns (with clear drop reason).

    Returns:
        ``FeatureSchema`` describing selected features, dropped columns, and
        which ablation feature groups exist in this dataset.
    """
    selected: list[str] = []
    dropped: dict[str, str] = {}

    for col in df.columns:
        if col == label_column:
            continue

        col_lower = col.lower()
        if col_lower in KNOWN_NON_REPRODUCIBLE_REASONS:
            dropped[col] = KNOWN_NON_REPRODUCIBLE_REASONS[col_lower]
            continue

        if col not in ALL_REPRODUCIBLE_FEATURES:
            dropped[col] = (
                "Not reproducible by live pefile extractor (no matching live feature definition)."
            )
            continue

        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.notna().sum() == 0:
            dropped[col] = "Non-numeric column after coercion."
            continue

        if drop_constant and numeric_series.nunique(dropna=True) <= 1:
            unique_vals = numeric_series.dropna().unique().tolist()
            val_desc = unique_vals[0] if unique_vals else "NaN"
            dropped[col] = f"Zero-variance constant column in dataset (always {val_desc})."
            continue

        selected.append(col)

    # Determine which semantic feature groups are present vs absent in this dataset
    selected_set = set(selected)
    available_groups: dict[str, list[str]] = {}
    unavailable_groups: dict[str, str] = {}

    for group_name, group_feats in REPRODUCIBLE_FEATURE_GROUPS.items():
        present = [f for f in group_feats if f in selected_set]
        if present:
            available_groups[group_name] = present
        else:
            unavailable_groups[group_name] = (
                f"Dataset contains no '{group_name}' columns; this group cannot be "
                "evaluated in ablation on this dataset (still extracted live for display/triage)."
            )

    logger.info(
        "Schema alignment complete: %d reproducible features selected, %d columns dropped.",
        len(selected),
        len(dropped),
    )
    for col, reason in dropped.items():
        logger.info("  Dropped column '%s': %s", col, reason)

    return FeatureSchema(
        selected_features=selected,
        label_column=label_column,
        dropped_columns=dropped,
        available_groups=available_groups,
        unavailable_groups=unavailable_groups,
    )


def align_features_to_schema(
    extracted_features: dict[str, float],
    schema: FeatureSchema,
    apply_clipping: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Reindex a live PE file's feature dict to the exact trained model schema.

    Missing schema columns are filled with ``0.0`` and logged as warnings so the
    predictor never crashes on partial parses.
    """
    warnings: list[str] = []
    row: dict[str, float] = {}

    for feat in schema.selected_features:
        if feat not in extracted_features:
            warnings.append(f"Feature '{feat}' missing from live extraction; defaulted to 0.0.")
            val = 0.0
        else:
            raw_val = extracted_features[feat]
            if raw_val is None or not np.isfinite(raw_val):
                warnings.append(f"Feature '{feat}' was non-finite; defaulted to 0.0.")
                val = 0.0
            else:
                val = float(raw_val)

        if apply_clipping and feat in schema.clip_bounds:
            lo, hi = schema.clip_bounds[feat]
            val = float(np.clip(val, lo, hi))

        row[feat] = val

    if warnings:
        logger.warning("Feature alignment produced %d warning(s).", len(warnings))

    df = pd.DataFrame([row], columns=schema.selected_features, dtype=np.float64)
    return df, warnings
