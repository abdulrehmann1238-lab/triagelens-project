"""SHAP explainability (global plots + per-file local explanations in plain English).

Uses ``shap.TreeExplainer`` for tree-based classifiers and falls back cleanly to
model-based / permutation-style feature attribution if SHAP fails. Every output
is explicitly framed as *model reasoning*, never proof of maliciousness.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_REASONING_NOTE = (
    "Model reasoning only: these feature attributions explain why the classifier "
    "shifted its probability score; they are statistical indicators, not proof of malice."
)

# Human-readable labels & plain-English descriptions for ClaMP and PE features.
_BINARY_FLAG_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "CreationYear": (
        "Valid PE compile timestamp year (1980–present)",
        "Unusual or forged PE compile timestamp year",
    ),
    "ImageBase": (
        "Standard 64 KB-aligned Windows ImageBase",
        "Non-standard or rebased ImageBase address",
    ),
    "SizeOfImage": (
        "SizeOfImage properly aligned to SectionAlignment",
        "SizeOfImage misaligned with SectionAlignment",
    ),
    "SizeOfHeaders": (
        "SizeOfHeaders properly aligned to FileAlignment",
        "SizeOfHeaders misaligned with FileAlignment",
    ),
    "LoaderFlags": (
        "Standard LoaderFlags (0)",
        "Non-zero obsolete LoaderFlags value",
    ),
    "fileinfo": (
        "Version metadata resource (VS_VERSIONINFO) is present",
        "Version metadata resource (VS_VERSIONINFO) is absent",
    ),
    "FH_char0": (
        "Base relocations are stripped (IMAGE_FILE_RELOCS_STRIPPED)",
        "Base relocations are retained",
    ),
    "FH_char2": (
        "COFF line numbers are stripped",
        "COFF line numbers flag is unset",
    ),
    "FH_char3": (
        "COFF local symbols are stripped",
        "COFF local symbols flag is unset",
    ),
    "FH_char5": (
        "Large Address Aware (>2 GB) flag is set",
        "Large Address Aware flag is unset",
    ),
    "FH_char7": (
        "32-bit machine flag (IMAGE_FILE_32BIT_MACHINE) is set",
        "32-bit machine flag is unset (e.g., 64-bit PE32+)",
    ),
    "FH_char8": (
        "Debug information is stripped (IMAGE_FILE_DEBUG_STRIPPED)",
        "Debug stripped flag is unset",
    ),
    "FH_char12": (
        "File is marked as a DLL (IMAGE_FILE_DLL)",
        "File is marked as an executable (not a DLL)",
    ),
    "OH_DLLchar0": (
        "ASLR / Dynamic Base security mitigation is enabled",
        "ASLR / Dynamic Base security mitigation is disabled",
    ),
    "OH_DLLchar1": (
        "Code Integrity enforcement (FORCE_INTEGRITY) is enabled",
        "Code Integrity enforcement flag is unset",
    ),
    "OH_DLLchar2": (
        "DEP / NX-Compat security mitigation is enabled",
        "DEP / NX-Compat security mitigation is disabled",
    ),
    "OH_DLLchar4": (
        "Structured Exception Handling is disabled (NO_SEH)",
        "Structured Exception Handling (SEH) is permitted",
    ),
    "OH_DLLchar7": (
        "Terminal Server Aware flag is enabled",
        "Terminal Server Aware flag is unset",
    ),
}


@dataclass
class FeatureExplanation:
    """Single feature attribution item for local per-file explanation."""

    feature: str
    value: float
    shap_value: float
    direction: str  # "toward_malicious" or "toward_benign"
    plain_english: str


@dataclass
class ExplanationResult:
    """Complete local explanation bundle for a single analyzed PE file."""

    method: str  # "shap_tree" or "fallback_importance"
    base_value: float
    top_features: list[FeatureExplanation] = field(default_factory=list)
    note: str = MODEL_REASONING_NOTE
    warnings: list[str] = field(default_factory=list)


def _extract_positive_class_shap(raw_shap: Any, n_features: int) -> np.ndarray:
    """Normalize SHAP output across versions into a 2D array ``(n_samples, n_features)``."""
    # Case 1: list of arrays [class_0, class_1]
    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0], dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    # Case 2: shap.Explanation object
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values

    arr = np.asarray(raw_shap, dtype=float)
    # Case 3: 3D array (n_samples, n_features, n_classes)
    if arr.ndim == 3:
        arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)

    if arr.shape[1] != n_features and arr.shape[0] == n_features:
        arr = arr.T
    return arr


def _extract_base_value(expected_value: Any) -> float:
    """Extract scalar positive-class expected value from a SHAP explainer."""
    arr = np.asarray(expected_value, dtype=float).ravel()
    if arr.size >= 2:
        return float(arr[1])
    if arr.size == 1:
        return float(arr[0])
    return 0.5


def render_plain_english(feature: str, value: float, shap_value: float) -> str:
    """Convert a feature value and SHAP contribution into a clear analyst sentence."""
    direction_phrase = (
        "pushed the model toward malicious"
        if shap_value >= 0
        else "pushed the model toward benign"
    )
    mag = abs(shap_value)

    # Binary ClaMP flags
    if feature in _BINARY_FLAG_DESCRIPTIONS:
        desc_true, desc_false = _BINARY_FLAG_DESCRIPTIONS[feature]
        fact = desc_true if value >= 0.5 else desc_false
        return f"{fact} ({feature}={int(round(value))}), which {direction_phrase} ({shap_value:+.3f})."

    # High-value PE metrics with domain-specific wording
    if feature == "E_file":
        level = "very high" if value >= 7.2 else ("elevated" if value >= 6.6 else "normal/moderate")
        extra = (
            " (often associated with packed, compressed, or encrypted files)"
            if value >= 7.0
            else ""
        )
        return (
            f"Overall file entropy is {level} ({value:.2f}/8.0){extra}, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "E_text":
        if value == 0.0:
            return (
                f"No standard `.text` code section was found (E_text=0.00), "
                f"which can happen in packed or resource-only PEs and {direction_phrase} ({shap_value:+.3f})."
            )
        level = "very high" if value >= 7.0 else ("normal" if value >= 5.0 else "low")
        extra = " (often seen in packed or encrypted code)" if value >= 7.0 else ""
        return (
            f"Section `.text` has {level} entropy ({value:.2f}/8.0){extra}, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "E_data":
        if value == 0.0:
            return f"Section `.data` has zero entropy or is absent (E_data=0.00), which {direction_phrase} ({shap_value:+.3f})."
        level = "high" if value >= 6.5 else "moderate/low"
        return (
            f"Section `.data` has {level} entropy ({value:.2f}/8.0), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "CheckSum":
        if value == 0:
            return (
                f"PE header CheckSum is zero (0), which is common in unsigned or modified binaries "
                f"and {direction_phrase} ({shap_value:+.3f})."
            )
        return (
            f"PE header CheckSum is populated ({int(value)}), common in signed/system binaries, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "sus_sections":
        return (
            f"Found {int(round(value))} section(s) with non-standard names (`sus_sections`), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "non_sus_sections":
        return (
            f"Found {int(round(value))} standard-named PE section(s) (`non_sus_sections`), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "NumberOfSections":
        return (
            f"PE contains {int(round(value))} total section(s) (`NumberOfSections`), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "filesize":
        kb = value / 1024.0
        return (
            f"File size is {kb:,.1f} KB ({int(value):,} bytes), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature in ("MajorLinkerVersion", "MinorLinkerVersion"):
        return (
            f"Linker version field `{feature}` is {int(round(value))} (reflects build toolchain), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature in (
        "MajorOperatingSystemVersion",
        "MinorOperatingSystemVersion",
        "MajorSubsystemVersion",
        "MinorSubsystemVersion",
        "MajorImageVersion",
        "MinorImageVersion",
    ):
        return (
            f"Header version field `{feature}` is {int(round(value))}, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "AddressOfEntryPoint":
        return (
            f"Entry point RVA (`AddressOfEntryPoint`) is 0x{int(value):X} ({int(value):,}), "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature in ("SizeOfCode", "SizeOfInitializedData", "SizeOfUninitializedData"):
        return (
            f"Header section size `{feature}` is {int(value):,} bytes, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "Subsystem":
        return (
            f"Target PE Subsystem code is {int(round(value))}, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    if feature == "e_lfanew":
        return (
            f"DOS header NT-offset `e_lfanew` is {int(round(value))} bytes, "
            f"which {direction_phrase} ({shap_value:+.3f})."
        )

    # Generic fallback template for remaining numeric header fields
    val_str = f"{int(round(value)):,}" if abs(value - round(value)) < 1e-6 else f"{value:.3f}"
    return (
        f"Feature `{feature}` has value {val_str} (impact {mag:.3f}), "
        f"which {direction_phrase} ({shap_value:+.3f})."
    )


def _fallback_local_explanation(
    raw_model: Any,
    aligned_df: pd.DataFrame,
    background_sample: pd.DataFrame | None,
    top_k: int,
    reason: str,
) -> ExplanationResult:
    """Graceful fallback attribution if SHAP fails (uses importance x standardized deviation)."""
    feature_names = list(aligned_df.columns)
    x_row = aligned_df.iloc[0].to_numpy(dtype=float)

    if hasattr(raw_model, "feature_importances_"):
        weights = np.asarray(raw_model.feature_importances_, dtype=float)
    elif hasattr(raw_model, "named_steps") and "clf" in raw_model.named_steps and hasattr(raw_model.named_steps["clf"], "coef_"):
        weights = np.asarray(raw_model.named_steps["clf"].coef_, dtype=float).ravel()
    else:
        weights = np.ones(len(feature_names), dtype=float) / max(1, len(feature_names))

    if background_sample is not None and len(background_sample) > 0:
        bg = background_sample[feature_names]
        means = bg.mean(axis=0).to_numpy(dtype=float)
        stds = bg.std(axis=0).replace(0, 1.0).to_numpy(dtype=float)
        z = np.clip((x_row - means) / stds, -3.0, 3.0)
        pseudo_contrib = weights * np.sign(z) * (np.abs(z) / 3.0)
    else:
        pseudo_contrib = weights

    order = np.argsort(np.abs(pseudo_contrib))[::-1][:top_k]
    items = [
        FeatureExplanation(
            feature=feature_names[i],
            value=float(x_row[i]),
            shap_value=round(float(pseudo_contrib[i]), 5),
            direction="toward_malicious" if pseudo_contrib[i] >= 0 else "toward_benign",
            plain_english=render_plain_english(
                feature_names[i], float(x_row[i]), float(pseudo_contrib[i])
            ),
        )
        for i in order
    ]
    return ExplanationResult(
        method="fallback_importance",
        base_value=0.5,
        top_features=items,
        note=MODEL_REASONING_NOTE,
        warnings=[f"SHAP TreeExplainer unavailable ({reason}); used fallback feature importance attribution."],
    )


def explain_prediction(
    raw_model: Any,
    aligned_df: pd.DataFrame,
    top_k: int = 8,
    background_sample: pd.DataFrame | None = None,
) -> ExplanationResult:
    """Explain a single PE prediction using SHAP TreeExplainer with graceful fallback.

    Args:
        raw_model: Uncalibrated base tree estimator (from ``model.joblib`` bundle).
        aligned_df: Single-row DataFrame aligned to ``feature_schema.json``.
        top_k: Number of top contributing features to return (default 8).
        background_sample: Optional training sample DataFrame for fallback stats.

    Returns:
        ``ExplanationResult`` with top-k ``FeatureExplanation`` items and plain-English text.
    """
    feature_names = list(aligned_df.columns)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        explainer = shap.TreeExplainer(raw_model)
        raw_shap = explainer.shap_values(aligned_df)
        shap_arr = _extract_positive_class_shap(raw_shap, len(feature_names))[0]
        base_val = _extract_base_value(explainer.expected_value)

        x_row = aligned_df.iloc[0].to_numpy(dtype=float)
        order = np.argsort(np.abs(shap_arr))[::-1][:top_k]

        items: list[FeatureExplanation] = []
        for i in order:
            sv = float(shap_arr[i])
            val = float(x_row[i])
            items.append(
                FeatureExplanation(
                    feature=feature_names[i],
                    value=val,
                    shap_value=round(sv, 5),
                    direction="toward_malicious" if sv >= 0 else "toward_benign",
                    plain_english=render_plain_english(feature_names[i], val, sv),
                )
            )
        return ExplanationResult(
            method="shap_tree",
            base_value=round(base_val, 5),
            top_features=items,
            note=MODEL_REASONING_NOTE,
        )
    except Exception as exc:
        logger.warning("SHAP TreeExplainer failed (%s); falling back to importance attribution.", exc)
        return _fallback_local_explanation(
            raw_model=raw_model,
            aligned_df=aligned_df,
            background_sample=background_sample,
            top_k=top_k,
            reason=str(exc),
        )


def generate_global_shap_plots(
    raw_model: Any,
    X_sample: pd.DataFrame,
    feature_names: list[str],
    figures_dir: Path,
    seed: int = 42,
    max_rows: int = 250,
) -> tuple[Path | None, Path | None]:
    """Generate global SHAP summary (beeswarm) and mean-|SHAP| bar plots as PNGs."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path = figures_dir / "shap_summary.png"
    bar_path = figures_dir / "shap_bar.png"

    sample_df = (
        X_sample[feature_names].sample(n=min(max_rows, len(X_sample)), random_state=seed)
        if len(X_sample) > max_rows
        else X_sample[feature_names].copy()
    )

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap

        explainer = shap.TreeExplainer(raw_model)
        raw_shap = explainer.shap_values(sample_df)
        shap_matrix = _extract_positive_class_shap(raw_shap, len(feature_names))

        # 1. SHAP Beeswarm Summary Plot (Top 15)
        plt.figure(figsize=(8.2, 6.0), dpi=150)
        shap.summary_plot(
            shap_matrix,
            sample_df,
            feature_names=feature_names,
            max_display=15,
            show=False,
        )
        plt.title("Global SHAP Summary (Top 15 Features — Model Reasoning)", fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(summary_path, bbox_inches="tight")
        plt.close()

        # 2. Mean |SHAP| Bar Plot (Top 15)
        mean_abs = np.mean(np.abs(shap_matrix), axis=0)
        order = np.argsort(mean_abs)[::-1][:15][::-1]
        fig, ax = plt.subplots(figsize=(7.6, 5.4), dpi=150)
        ax.barh(
            [feature_names[i] for i in order],
            mean_abs[order],
            color="#0284c7",
            alpha=0.9,
        )
        ax.set_xlabel("Mean |SHAP value| (average impact on model output)", fontweight="bold")
        ax.set_title("Global SHAP Feature Impact (Top 15)", fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(bar_path)
        plt.close(fig)

        logger.info("Saved global SHAP plots to %s and %s", summary_path, bar_path)
        return summary_path, bar_path
    except Exception as exc:
        logger.warning("Failed to generate global SHAP plots: %s", exc)
        return None, None
