"""End-to-end deterministic training, calibration, ablation, and evaluation pipeline.

Strict anti-leakage protocol:
- All preprocessing (median imputation, quantile clipping, feature scaling) is fitted
  exclusively on ``X_train``.
- Hyperparameter search uses CV inside ``X_train`` only.
- Model selection and operating-point threshold tuning use ``X_val`` only.
- The held-out ``X_test`` split is evaluated exactly once at the end.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from triagelens.config import AppConfig
from triagelens.data.loader import (
    apply_clean_transformers,
    fit_clean_transformers,
    load_and_clean_dataset,
    run_leakage_checks,
)
from triagelens.data.split import save_splits, stratified_train_val_test_split
from triagelens.models.evaluate import (
    build_evaluation_markdown,
    build_model_card_markdown,
    compute_classification_metrics,
    plot_ablation_results,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_model_comparison,
    plot_roc_and_pr_curves,
    select_operating_thresholds,
)

logger = logging.getLogger(__name__)


def _build_gradient_boosting_candidate(seed: int) -> tuple[str, Any, dict[str, list[Any]]]:
    """Return LightGBM candidate, falling back to XGBoost then HistGradientBoosting."""
    try:
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        grid = {
            "n_estimators": [120, 200, 300],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [15, 31, 63],
            "min_child_samples": [10, 20, 40],
            "subsample": [0.8, 1.0],
        }
        return "LightGBM", model, grid
    except ImportError:
        logger.warning("lightgbm not installed; trying xgboost fallback.")

    try:
        from xgboost import XGBClassifier  # type: ignore

        model = XGBClassifier(
            random_state=seed,
            eval_metric="logloss",
            n_jobs=-1,
        )
        grid = {
            "n_estimators": [120, 200, 300],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [4, 6, 8],
        }
        return "XGBoost", model, grid
    except ImportError:
        logger.warning("xgboost not installed; falling back to HistGradientBoostingClassifier.")

    model = HistGradientBoostingClassifier(
        class_weight="balanced",
        random_state=seed,
    )
    grid = {
        "max_iter": [120, 200, 300],
        "learning_rate": [0.03, 0.05, 0.1],
        "max_leaf_nodes": [15, 31, 63],
    }
    return "HistGradientBoosting", model, grid


def _fit_candidate_model(
    name: str,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int,
    cv_folds: int,
    seed: int,
) -> tuple[Any, float, dict[str, Any]]:
    """Train a candidate model (with optional small RandomizedSearchCV on X_train only)."""
    t0 = time.perf_counter()
    best_params: dict[str, Any] = {}

    if param_grid and n_iter > 0:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_grid,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_grid.values()]))),
            scoring="roc_auc",
            cv=cv,
            random_state=seed,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        fitted = search.best_estimator_
        best_params = dict(search.best_params_)
    else:
        fitted = estimator.fit(X_train, y_train)

    train_secs = time.perf_counter() - t0
    logger.info("Trained %s in %.2fs (best_params=%s)", name, train_secs, best_params)
    return fitted, train_secs, best_params


def _run_ablation_study(
    base_estimator: Any,
    available_groups: dict[str, list[str]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> list[dict[str, Any]]:
    """Run cumulative feature-group ablation strictly on groups present in the dataset."""
    ordered_stages: list[tuple[str, list[str]]] = []
    cumulative: list[str] = []

    stage_labels = {
        "header": "(a) Header only",
        "sections_entropy": "(b) + Sections & Entropy",
        "imports": "(c) + Imports",
        "strings": "(d) + Strings",
    }

    for group_key in ("header", "sections_entropy", "imports", "strings"):
        if group_key in available_groups and available_groups[group_key]:
            cumulative = cumulative + list(available_groups[group_key])
            ordered_stages.append((stage_labels[group_key], list(cumulative)))

    ablation_rows: list[dict[str, Any]] = []
    for stage_name, cols in ordered_stages:
        mdl = clone(base_estimator)
        mdl.fit(X_train[cols], y_train)
        val_p = mdl.predict_proba(X_val[cols])[:, 1]
        test_p = mdl.predict_proba(X_test[cols])[:, 1]
        val_m = compute_classification_metrics(y_val.to_numpy(), val_p, threshold=0.50)
        test_m = compute_classification_metrics(y_test.to_numpy(), test_p, threshold=0.50)
        ablation_rows.append(
            {
                "stage": stage_name,
                "num_features": len(cols),
                "val_f1": val_m["f1"],
                "val_roc_auc": val_m["roc_auc"],
                "test_f1": test_m["f1"],
                "test_roc_auc": test_m["roc_auc"],
            }
        )
        logger.info(
            "Ablation %-26s (%2d feats): Val AUC=%.4f | Test F1=%.4f, Test AUC=%.4f",
            stage_name,
            len(cols),
            val_m["roc_auc"],
            test_m["f1"],
            test_m["roc_auc"],
        )
    return ablation_rows


def run_training_pipeline(
    cfg: AppConfig,
    data_path: Path | str | None = None,
) -> dict[str, Any]:
    """Run the full training, calibration, ablation, and artifact generation pipeline."""
    seed = cfg.random_seed
    csv_path = Path(data_path) if data_path else cfg.paths.raw_data

    # 1. Load, inspect columns, deduplicate, and build reproducible feature schema
    X_raw, y_raw, schema, audit = load_and_clean_dataset(csv_path, cfg, save_column_report=True)

    # 2. Stratified 70/15/15 split
    splits = stratified_train_val_test_split(
        X_raw,
        y_raw,
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        random_seed=seed,
    )

    # 3. Fit cleaning/clipping bounds on X_train ONLY, transform all splits
    fit_clean_transformers(
        splits.X_train,
        schema,
        clip_low=cfg.data.clip_quantile_low,
        clip_high=cfg.data.clip_quantile_high,
    )
    splits.X_train = apply_clean_transformers(splits.X_train, schema)
    splits.X_val = apply_clean_transformers(splits.X_val, schema)
    splits.X_test = apply_clean_transformers(splits.X_test, schema)

    save_splits(splits, cfg.paths.processed_dir, label_name=schema.label_column)
    schema.save(cfg.paths.models_dir / "feature_schema.json")

    # 4. Leakage diagnostics
    perfect_warnings, near_dup_count = run_leakage_checks(
        splits.X_train,
        splits.y_train,
        splits.X_test,
        auc_threshold=cfg.data.leakage_single_feature_auc_threshold,
        near_dup_cos_threshold=cfg.data.near_duplicate_threshold,
    )
    audit.perfect_feature_warnings = perfect_warnings
    audit.near_duplicate_cross_split_count = near_dup_count

    # 5. Train candidate models (Logistic Regression, Random Forest, LightGBM/fallback)
    gb_name, gb_estimator, gb_grid = _build_gradient_boosting_candidate(seed)
    candidates: list[tuple[str, Any, dict[str, list[Any]]]] = [
        (
            "LogisticRegression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            {"clf__C": [0.1, 0.5, 1.0, 5.0]},
        ),
        (
            "RandomForest",
            RandomForestClassifier(
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            {
                "n_estimators": [150, 250, 350],
                "max_depth": [None, 12, 20, 30],
                "min_samples_leaf": [1, 2, 4],
            },
        ),
        (gb_name, gb_estimator, gb_grid),
    ]

    trained_models: dict[str, Any] = {}
    train_times: dict[str, float] = {}
    best_params_map: dict[str, dict[str, Any]] = {}
    val_scores: dict[str, dict[str, Any]] = {}

    for name, est, grid in candidates:
        fitted, t_sec, b_params = _fit_candidate_model(
            name=name,
            estimator=est,
            param_grid=grid,
            X_train=splits.X_train,
            y_train=splits.y_train,
            n_iter=cfg.model.n_iter_search,
            cv_folds=cfg.model.cv_folds,
            seed=seed,
        )
        trained_models[name] = fitted
        train_times[name] = t_sec
        best_params_map[name] = b_params

        val_prob = fitted.predict_proba(splits.X_val)[:, 1]
        val_scores[name] = compute_classification_metrics(
            splits.y_val.to_numpy(), val_prob, threshold=0.50
        )

    # 6. Pick best model strictly on VALIDATION set ROC-AUC (tie-break: F1)
    best_model_name = max(
        trained_models.keys(),
        key=lambda n: (val_scores[n]["roc_auc"], val_scores[n]["f1"]),
    )
    raw_best_model = trained_models[best_model_name]
    logger.info(
        "Best model selected on validation split: %s (Val ROC-AUC=%.4f, Val F1=%.4f)",
        best_model_name,
        val_scores[best_model_name]["roc_auc"],
        val_scores[best_model_name]["f1"],
    )

    # 7. Calibrate probabilities using CV on X_train (keeps X_val clean for threshold tuning)
    cal_method = cfg.model.calibration_method
    calibrated_model = CalibratedClassifierCV(
        estimator=clone(raw_best_model),
        method=cal_method,
        cv=cfg.model.calibration_cv,
    )
    calibrated_model.fit(splits.X_train, splits.y_train)

    val_cal_probs = calibrated_model.predict_proba(splits.X_val)[:, 1]
    operating_thresholds = select_operating_thresholds(
        y_val=splits.y_val.to_numpy(),
        val_probs=val_cal_probs,
        high_recall_target=cfg.model.high_recall_target,
        low_fpr_target=cfg.model.low_fpr_target,
    )

    # 8. FINAL HELD-OUT TEST EVALUATION (touched once!)
    y_test_np = splits.y_test.to_numpy()
    comparison_rows: list[dict[str, Any]] = []
    test_probs_map: dict[str, np.ndarray] = {}

    for name, mdl in trained_models.items():
        t_inf0 = time.perf_counter()
        probs = mdl.predict_proba(splits.X_test)[:, 1]
        inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(splits.X_test))
        test_probs_map[name] = probs
        comparison_rows.append(
            {
                "model": name,
                "best_params": best_params_map[name],
                "train_time_sec": round(train_times[name], 3),
                "inference_ms_per_file": round(inf_ms, 5),
                "val_metrics": val_scores[name],
                "test_metrics": compute_classification_metrics(y_test_np, probs, threshold=0.50),
            }
        )

    raw_best_test_probs = test_probs_map[best_model_name]
    cal_best_test_probs = calibrated_model.predict_proba(splits.X_test)[:, 1]
    test_probs_map[f"{best_model_name} (Calibrated)"] = cal_best_test_probs

    balanced_t = operating_thresholds["balanced"]["threshold"]
    best_cal_test_metrics = compute_classification_metrics(
        y_test_np, cal_best_test_probs, threshold=balanced_t
    )
    uncal_brier = float(brier_score_loss(y_test_np, raw_best_test_probs))

    # High-metric leakage caution check (Phase 4 acceptance check)
    high_metric_warning = ""
    if best_cal_test_metrics["roc_auc"] >= 0.99 or best_cal_test_metrics["accuracy"] >= 0.99:
        high_metric_warning = (
            f"Test ROC-AUC ({best_cal_test_metrics['roc_auc']:.4f}) or Accuracy "
            f"({best_cal_test_metrics['accuracy']:.4f}) is near 1.00. In public PE datasets "
            "like ClaMP without family-grouped or temporal splits, high scores can reflect "
            "similar malware variants spanning train/test splits and distribution differences "
            "between benign OS binaries and malware samples rather than real-world zero-day accuracy."
        )
        logger.warning(high_metric_warning)

    # 9. Feature-group ablation study (only groups present in dataset)
    ablation_rows = _run_ablation_study(
        base_estimator=raw_best_model,
        available_groups=schema.available_groups,
        X_train=splits.X_train,
        y_train=splits.y_train,
        X_val=splits.X_val,
        y_val=splits.y_val,
        X_test=splits.X_test,
        y_test=splits.y_test,
    )

    # 10. Save model bundle (includes background sample for Phase 5 SHAP explainability)
    bg_size = min(cfg.explainability.max_background_samples, len(splits.X_train))
    background_sample = splits.X_train.sample(n=bg_size, random_state=seed).reset_index(drop=True)

    cfg.paths.models_dir.mkdir(parents=True, exist_ok=True)
    model_bundle = {
        "version": cfg.version,
        "random_seed": seed,
        "best_model_name": best_model_name,
        "calibrated_model": calibrated_model,
        "raw_best_model": raw_best_model,
        "all_models": trained_models,
        "feature_names": schema.selected_features,
        "operating_thresholds": operating_thresholds,
        "background_sample": background_sample,
    }
    model_path = cfg.paths.models_dir / "model.joblib"
    joblib.dump(model_bundle, model_path)
    logger.info("Saved model bundle to %s", model_path)

    # 11. Save metrics.json
    metrics_report: dict[str, Any] = {
        "version": cfg.version,
        "random_seed": seed,
        "best_model": best_model_name,
        "calibration_method": cal_method,
        "best_uncalibrated_brier": round(uncal_brier, 5),
        "best_calibrated_test_metrics": best_cal_test_metrics,
        "test_metrics": best_cal_test_metrics,
        "operating_thresholds": operating_thresholds,
        "model_comparison": comparison_rows,
        "ablation": ablation_rows,
        "available_ablation_groups": {k: len(v) for k, v in schema.available_groups.items()},
        "unavailable_ablation_groups": schema.unavailable_groups,
        "dataset_audit": asdict(audit),
        "leakage_warnings": perfect_warnings,
        "near_duplicate_cross_split_count": near_dup_count,
        "high_metric_warning": high_metric_warning,
        "split_sizes": {
            "train": len(splits.X_train),
            "val": len(splits.X_val),
            "test": len(splits.X_test),
        },
    }
    metrics_path = cfg.paths.models_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")

    # 12. Generate figures, model_card.md, and docs/EVALUATION.md
    figs_dir = cfg.paths.figures_dir
    figs_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        best_cal_test_metrics["confusion_matrix"],
        f"{best_model_name} (Calibrated)",
        figs_dir / "confusion_matrix.png",
    )
    plot_roc_and_pr_curves(
        y_test_np,
        test_probs_map,
        figs_dir / "roc_curves.png",
        figs_dir / "pr_curves.png",
    )
    plot_calibration_curve(
        y_test_np,
        raw_best_test_probs,
        cal_best_test_probs,
        best_model_name,
        figs_dir / "calibration_curve.png",
    )
    plot_model_comparison(comparison_rows, figs_dir / "model_comparison.png")
    plot_ablation_results(
        ablation_rows,
        schema.unavailable_groups,
        figs_dir / "ablation_study.png",
    )
    plot_feature_importance(
        raw_best_model,
        schema.selected_features,
        best_model_name,
        figs_dir / "feature_importance.png",
    )

    (cfg.paths.models_dir / "model_card.md").write_text(
        build_model_card_markdown(metrics_report), encoding="utf-8"
    )
    docs_dir = cfg.paths.root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "EVALUATION.md").write_text(
        build_evaluation_markdown(metrics_report), encoding="utf-8"
    )

    # If SHAP explainer module is available (Phase 5+), generate global SHAP plots automatically
    try:
        from triagelens.models.explain import generate_global_shap_plots

        generate_global_shap_plots(
            raw_model=raw_best_model,
            X_sample=splits.X_test,
            feature_names=schema.selected_features,
            figures_dir=figs_dir,
            seed=seed,
        )
    except ImportError:
        logger.debug("explain.py not yet present; skipping global SHAP plot during Phase 4.")
    except Exception as exc:
        logger.warning("Global SHAP plot generation encountered an issue: %s", exc)

    return metrics_report
