"""Configuration loader and logging setup for TriageLens."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Resolve repository root relative to src/triagelens/config.py -> ../../..
PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class PathConfig:
    """Resolved filesystem paths for data, models, rules, and reports."""

    root: Path
    raw_data: Path
    processed_dir: Path
    models_dir: Path
    rules_dir: Path
    reports_dir: Path
    figures_dir: Path
    samples_report_dir: Path


@dataclass(frozen=True)
class SafetyConfig:
    """Safety guardrails for static file inspection."""

    max_file_size_mb: float = 50.0
    max_string_scan_bytes: int = 2_097_152
    disclaimer: str = "Static analysis only. Do not run unknown files."

    @property
    def max_file_size_bytes(self) -> int:
        return int(self.max_file_size_mb * 1024 * 1024)


@dataclass(frozen=True)
class DataConfig:
    """Dataset cleaning, splitting, and leakage check settings."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    clip_quantile_low: float = 0.0
    clip_quantile_high: float = 0.999
    leakage_single_feature_auc_threshold: float = 0.995
    near_duplicate_threshold: float = 0.9999


@dataclass(frozen=True)
class ModelConfig:
    """Training, calibration, and operating-point selection settings."""

    calibration_method: str = "isotonic"
    calibration_cv: int = 5
    n_iter_search: int = 8
    cv_folds: int = 3
    primary_metric: str = "roc_auc"
    high_recall_target: float = 0.95
    low_fpr_target: float = 0.02


@dataclass(frozen=True)
class TriageConfig:
    """Thresholds and rules for combining ML, YARA, and heuristics."""

    threshold_high: float = 0.70
    threshold_mid: float = 0.40
    packer_suspicion_high: float = 0.60
    max_parse_warnings_for_conclusive: int = 5


@dataclass(frozen=True)
class ExplainabilityConfig:
    """SHAP explainability settings."""

    top_k_features: int = 8
    max_background_samples: int = 200


@dataclass(frozen=True)
class AppConfig:
    """Top-level configuration container for TriageLens."""

    name: str
    version: str
    random_seed: int
    paths: PathConfig
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    triage: TriageConfig = field(default_factory=TriageConfig)
    explainability: ExplainabilityConfig = field(default_factory=ExplainabilityConfig)


def _resolve_path(root: Path, raw_value: str) -> Path:
    """Resolve a path relative to the repository root unless already absolute."""
    candidate = Path(raw_value)
    return candidate if candidate.is_absolute() else (root / candidate).resolve()


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load TriageLens configuration from YAML with sensible defaults.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            ``configs/config.yaml`` under the repository root.

    Returns:
        An immutable ``AppConfig`` instance with resolved ``pathlib.Path`` entries.
    """
    cfg_file = Path(config_path).resolve() if config_path else DEFAULT_CONFIG_PATH
    raw: dict[str, Any] = {}
    if cfg_file.exists():
        with cfg_file.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}

    # Anchor relative paths to repo root (parent of configs/ if standard layout)
    root = REPO_ROOT

    project_raw = raw.get("project", {})
    paths_raw = raw.get("paths", {})
    safety_raw = raw.get("safety", {})
    data_raw = raw.get("data", {})
    model_raw = raw.get("model", {})
    triage_raw = raw.get("triage", {})
    explain_raw = raw.get("explainability", {})

    paths = PathConfig(
        root=root,
        raw_data=_resolve_path(root, paths_raw.get("raw_data", "data/raw/ClaMP_Integrated-5184.csv")),
        processed_dir=_resolve_path(root, paths_raw.get("processed_dir", "data/processed")),
        models_dir=_resolve_path(root, paths_raw.get("models_dir", "models")),
        rules_dir=_resolve_path(root, paths_raw.get("rules_dir", "rules")),
        reports_dir=_resolve_path(root, paths_raw.get("reports_dir", "reports")),
        figures_dir=_resolve_path(root, paths_raw.get("figures_dir", "reports/figures")),
        samples_report_dir=_resolve_path(root, paths_raw.get("samples_report_dir", "reports/samples")),
    )

    return AppConfig(
        name=str(project_raw.get("name", "TriageLens")),
        version=str(project_raw.get("version", "0.1.0")),
        random_seed=int(project_raw.get("random_seed", 42)),
        paths=paths,
        safety=SafetyConfig(
            max_file_size_mb=float(safety_raw.get("max_file_size_mb", 50.0)),
            max_string_scan_bytes=int(safety_raw.get("max_string_scan_bytes", 2_097_152)),
            disclaimer=str(
                safety_raw.get("disclaimer", "Static analysis only. Do not run unknown files.")
            ),
        ),
        data=DataConfig(
            train_ratio=float(data_raw.get("train_ratio", 0.70)),
            val_ratio=float(data_raw.get("val_ratio", 0.15)),
            test_ratio=float(data_raw.get("test_ratio", 0.15)),
            clip_quantile_low=float(data_raw.get("clip_quantile_low", 0.0)),
            clip_quantile_high=float(data_raw.get("clip_quantile_high", 0.999)),
            leakage_single_feature_auc_threshold=float(
                data_raw.get("leakage_single_feature_auc_threshold", 0.995)
            ),
            near_duplicate_threshold=float(data_raw.get("near_duplicate_threshold", 0.9999)),
        ),
        model=ModelConfig(
            calibration_method=str(model_raw.get("calibration_method", "isotonic")),
            calibration_cv=int(model_raw.get("calibration_cv", 5)),
            n_iter_search=int(model_raw.get("n_iter_search", 8)),
            cv_folds=int(model_raw.get("cv_folds", 3)),
            primary_metric=str(model_raw.get("primary_metric", "roc_auc")),
            high_recall_target=float(model_raw.get("high_recall_target", 0.95)),
            low_fpr_target=float(model_raw.get("low_fpr_target", 0.02)),
        ),
        triage=TriageConfig(
            threshold_high=float(triage_raw.get("threshold_high", 0.70)),
            threshold_mid=float(triage_raw.get("threshold_mid", 0.40)),
            packer_suspicion_high=float(triage_raw.get("packer_suspicion_high", 0.60)),
            max_parse_warnings_for_conclusive=int(
                triage_raw.get("max_parse_warnings_for_conclusive", 5)
            ),
        ),
        explainability=ExplainabilityConfig(
            top_k_features=int(explain_raw.get("top_k_features", 8)),
            max_background_samples=int(explain_raw.get("max_background_samples", 200)),
        ),
    )


def configure_logging(verbose: bool = False) -> logging.Logger:
    """Configure root logging for the ``triagelens`` package."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    return logging.getLogger("triagelens")
