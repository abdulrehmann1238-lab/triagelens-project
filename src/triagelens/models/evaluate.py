"""Evaluation metrics, plots, model card, and evaluation report generation."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Non-interactive backend so plotting works cleanly headless on Windows/Linux/macOS
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from triagelens.config import AppConfig

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute a complete set of binary classification metrics at a given threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 5),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def select_operating_thresholds(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    high_recall_target: float = 0.95,
    low_fpr_target: float = 0.02,
) -> dict[str, dict[str, Any]]:
    """Select balanced, high-recall, and low-FPR thresholds strictly on the validation set."""
    grid = np.linspace(0.05, 0.95, 181)

    # 1. Balanced (maximize F1 on validation)
    best_f1 = -1.0
    best_t = 0.50
    for t in grid:
        score = f1_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_t = float(t)

    # 2. High-recall operating point: highest threshold maintaining recall >= target
    high_recall_t = 0.10
    for t in reversed(grid):
        rec = recall_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if rec >= high_recall_target:
            high_recall_t = float(t)
            break

    # 3. Low-FPR operating point: lowest threshold maintaining FPR <= target
    low_fpr_t = 0.90
    for t in grid:
        y_pred = (val_probs >= t).astype(int)
        tn, fp, _, _ = confusion_matrix(y_val, y_pred, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        if fpr <= low_fpr_target:
            low_fpr_t = float(t)
            break

    return {
        "balanced": {
            "threshold": round(best_t, 4),
            "description": "Validation F1-optimal threshold",
            "val_metrics": compute_classification_metrics(y_val, val_probs, best_t),
        },
        "high_recall": {
            "threshold": round(high_recall_t, 4),
            "description": f"High-recall operating point (target recall >= {high_recall_target:.0%})",
            "val_metrics": compute_classification_metrics(y_val, val_probs, high_recall_t),
        },
        "low_false_positives": {
            "threshold": round(low_fpr_t, 4),
            "description": f"Low-FPR operating point (target FPR <= {low_fpr_target:.0%})",
            "val_metrics": compute_classification_metrics(y_val, val_probs, low_fpr_t),
        },
    }


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.35)


def plot_confusion_matrix(
    cm_dict: dict[str, int],
    model_name: str,
    out_path: Path,
) -> Path:
    """Save an annotated confusion matrix PNG."""
    matrix = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=150)
    im = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Benign (0)", "Malicious (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(f"Test Confusion Matrix — {model_name}", fontweight="bold", pad=12)

    thresh = matrix.max() / 2.0
    total = matrix.sum()
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            pct = (val / total * 100.0) if total else 0.0
            color = "white" if val > thresh else "black"
            ax.text(
                j,
                i,
                f"{val}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    model_test_probs: dict[str, np.ndarray],
    roc_path: Path,
    pr_path: Path,
) -> tuple[Path, Path]:
    """Save ROC and Precision-Recall curve comparisons across all trained models."""
    colors = ["#2563eb", "#059669", "#dc2626", "#7c3aed"]

    # ROC Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    for idx, (name, probs) in enumerate(model_test_probs.items()):
        fpr, tpr, _ = roc_curve(y_test, probs)
        auc_val = roc_auc_score(y_test, probs)
        ax.plot(fpr, tpr, lw=2.0, color=colors[idx % len(colors)], label=f"{name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall)", fontweight="bold")
    ax.set_title("ROC Curves — Held-Out Test Set", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    roc_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(roc_path)
    plt.close(fig)

    # PR Curves
    fig, ax = plt.subplots(figsize=(6.5, 5.2), dpi=150)
    for idx, (name, probs) in enumerate(model_test_probs.items()):
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        ax.plot(rec, prec, lw=2.0, color=colors[idx % len(colors)], label=f"{name} (PR-AUC = {ap:.4f})")
    baseline = float(np.mean(y_test))
    ax.axhline(baseline, color="gray", linestyle="--", lw=1.0, label=f"Positive Rate ({baseline:.2f})")
    ax.set_xlabel("Recall", fontweight="bold")
    ax.set_ylabel("Precision", fontweight="bold")
    ax.set_title("Precision-Recall Curves — Held-Out Test Set", fontweight="bold")
    ax.legend(loc="lower left", frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    fig.savefig(pr_path)
    plt.close(fig)

    return roc_path, pr_path


def plot_calibration_curve(
    y_test: np.ndarray,
    raw_probs: np.ndarray,
    calibrated_probs: np.ndarray,
    model_name: str,
    out_path: Path,
) -> Path:
    """Save reliability diagram comparing uncalibrated vs calibrated probabilities."""
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=150)
    raw_brier = brier_score_loss(y_test, raw_probs)
    cal_brier = brier_score_loss(y_test, calibrated_probs)

    frac_raw, mean_raw = calibration_curve(y_test, raw_probs, n_bins=10, strategy="uniform")
    frac_cal, mean_cal = calibration_curve(y_test, calibrated_probs, n_bins=10, strategy="uniform")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Perfect Calibration")
    ax.plot(mean_raw, frac_raw, "o-", lw=2.0, color="#ea580c", label=f"Uncalibrated (Brier={raw_brier:.4f})")
    ax.plot(mean_cal, frac_cal, "s-", lw=2.2, color="#2563eb", label=f"Calibrated (Brier={cal_brier:.4f})")

    ax.set_xlabel("Mean Predicted Probability", fontweight="bold")
    ax.set_ylabel("Observed Fraction of Positives", fontweight="bold")
    ax.set_title(f"Probability Calibration — {model_name}", fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_model_comparison(
    comparison_rows: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Save grouped bar chart comparing Accuracy, F1, ROC-AUC, and PR-AUC."""
    names = [r["model"] for r in comparison_rows]
    metrics_keys = ["accuracy", "f1", "roc_auc", "pr_auc"]
    labels = ["Accuracy", "F1", "ROC-AUC", "PR-AUC"]
    colors = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b"]

    x = np.arange(len(names))
    width = 0.19

    fig, ax = plt.subplots(figsize=(8.0, 4.8), dpi=150)
    for idx, (m_key, m_label) in enumerate(zip(metrics_keys, labels)):
        vals = [float(r["test_metrics"][m_key]) for r in comparison_rows]
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=m_label, color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax.set_xticks(x, labels=names)
    ax.set_ylim(0.0, 1.09)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Model Comparison on Held-Out Test Set", fontweight="bold")
    ax.legend(loc="lower right", ncol=4, frameon=True)
    _style_ax(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ablation_results(
    ablation_rows: list[dict[str, Any]],
    unavailable_groups: dict[str, str],
    out_path: Path,
) -> Path:
    """Save ablation bar chart for evaluated feature groups with honest note on absent groups."""
    labels = [r["stage"] for r in ablation_rows]
    f1_vals = [float(r["test_f1"]) for r in ablation_rows]
    auc_vals = [float(r["test_roc_auc"]) for r in ablation_rows]

    x = np.arange(len(labels))
    width = 0.32

    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    b1 = ax.bar(x - width / 2, f1_vals, width, label="Test F1", color="#0ea5e9")
    b2 = ax.bar(x + width / 2, auc_vals, width, label="Test ROC-AUC", color="#6366f1")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.4f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_xticks(x, labels=labels)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title("Feature-Group Ablation Study (Held-Out Test Set)", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    _style_ax(ax)

    if unavailable_groups:
        missing_names = ", ".join(unavailable_groups.keys())
        fig.text(
            0.5,
            0.01,
            f"Note: Groups [{missing_names}] are absent in this dataset and could not be ablated (extracted live for display/triage).",
            ha="center",
            fontsize=8,
            style="italic",
            color="#475569",
        )
        fig.subplots_adjust(bottom=0.18)
    else:
        fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_feature_importance(
    estimator: Any,
    feature_names: list[str],
    model_name: str,
    out_path: Path,
    top_n: int = 15,
) -> Path | None:
    """Save horizontal bar chart of top native model feature importances."""
    importances: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "named_steps") and "clf" in estimator.named_steps:
        clf = estimator.named_steps["clf"]
        if hasattr(clf, "coef_"):
            importances = np.abs(np.asarray(clf.coef_, dtype=float).ravel())

    if importances is None or len(importances) != len(feature_names):
        return None

    order = np.argsort(importances)[::-1][:top_n][::-1]
    top_names = [feature_names[i] for i in order]
    top_vals = importances[order]

    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=150)
    ax.barh(top_names, top_vals, color="#2563eb", alpha=0.88)
    ax.set_xlabel("Importance", fontweight="bold")
    ax.set_title(f"Top {len(top_names)} Feature Importances — {model_name}", fontweight="bold")
    _style_ax(ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def build_model_card_markdown(metrics_report: dict[str, Any]) -> str:
    """Generate ``models/model_card.md`` covering dataset, metrics, leakage, and limitations."""
    audit = metrics_report["dataset_audit"]
    best_name = metrics_report["best_model"]
    test_m = metrics_report["best_calibrated_test_metrics"]
    thresholds = metrics_report["operating_thresholds"]
    ablation = metrics_report["ablation"]
    unavail = metrics_report["unavailable_ablation_groups"]
    leakage_warn = metrics_report.get("leakage_warnings", [])
    near_dups = metrics_report.get("near_duplicate_cross_split_count", 0)
    high_score_note = metrics_report.get("high_metric_warning", "")

    lines = [
        "# TriageLens Model Card",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Selected Model:** `{best_name}` (with probability calibration: `{metrics_report['calibration_method']}`)",
        f"- **Primary Dataset:** `{Path(audit['dataset_path']).name}` ({audit['raw_rows']} raw rows, {audit['clean_rows']} deduplicated rows)",
        f"- **Reproducible Features Used:** {audit['selected_feature_count']} (dropped {len(audit['dropped_columns'])} non-reproducible or zero-variance columns)",
        f"- **Random Seed:** `{metrics_report['random_seed']}`",
        "",
        "## 1. Held-Out Test Performance (Best Calibrated Model)",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Accuracy | {test_m['accuracy']:.4f} |",
        f"| Precision | {test_m['precision']:.4f} |",
        f"| Recall | {test_m['recall']:.4f} |",
        f"| F1 Score | {test_m['f1']:.4f} |",
        f"| ROC-AUC | {test_m['roc_auc']:.4f} |",
        f"| PR-AUC | {test_m['pr_auc']:.4f} |",
        f"| False Positive Rate (FPR) | {test_m['fpr']:.4f} |",
        f"| False Negative Rate (FNR) | {test_m['fnr']:.4f} |",
        f"| Brier Score (calibrated) | {test_m['brier_score']:.5f} |",
        "",
        "## 2. Validation-Selected Operating Points",
        "",
        "| Operating Mode | Threshold | Val Recall | Val FPR | Val F1 |",
        "|---|---|---|---|---|",
    ]
    for mode_key, entry in thresholds.items():
        vm = entry["val_metrics"]
        lines.append(
            f"| `{mode_key}` | {entry['threshold']:.4f} | {vm['recall']:.4f} | {vm['fpr']:.4f} | {vm['f1']:.4f} |"
        )

    lines += [
        "",
        "## 3. Feature-Group Ablation Summary",
        "",
        "| Stage | Features | Test F1 | Test ROC-AUC |",
        "|---|---|---|---|",
    ]
    for row in ablation:
        lines.append(
            f"| {row['stage']} | {row['num_features']} | {row['test_f1']:.4f} | {row['test_roc_auc']:.4f} |"
        )

    if unavail:
        lines += [
            "",
            "**Feature groups NOT evaluated in ablation (absent from dataset):**",
        ]
        for grp, reason in unavail.items():
            lines.append(f"- `{grp}`: {reason}")

    lines += [
        "",
        "## 4. Data Leakage & Split Diagnostics",
        "",
        f"- **Split Strategy:** {audit['split_limitation_note']}",
        f"- **Cross-split Near-Duplicates:** {near_dups} held-out test rows have cosine similarity >= 0.9999 to at least one training row (after removing {audit['duplicates_removed']} exact duplicates).",
    ]
    if leakage_warn:
        lines.append("- **Single-Feature Perfect Predictor Warnings:**")
        for w in leakage_warn:
            lines.append(f"  - `{w['feature']}` (single-feature ROC-AUC = {w['single_feature_roc_auc']})")
    else:
        lines.append("- **Single-Feature Perfect Predictor Warnings:** None triggered (no single feature exceeded the 0.995 ROC-AUC threshold).")

    if high_score_note:
        lines.append(f"- **High-Metric Leakage Caution:** {high_score_note}")

    lines += [
        "",
        "## 5. Limitations & Responsible Use (Mandatory Disclosure)",
        "",
        "1. **Dataset Age and Bias:** `ClaMP_Integrated-5184.csv` was collected circa 2015–2016 and consists overwhelmingly of 32-bit Windows PE files. Modern 64-bit Windows 10/11 executables differ significantly in linker versions, ASLR/CFG flags, and section layout (distribution shift).",
        "2. **Possible Train/Test Leakage in Public Datasets:** Without malware family labels or compile-time splits, variants from the same malware family can appear in both training and test splits, inflating offline test metrics relative to zero-day performance.",
        "3. **Static-Only Visibility (No Dynamic Behavior):** TriageLens never executes samples. Runtime behaviors such as C2 communication, process hollowing, or delayed decryption are invisible to static header inspection.",
        "4. **Vulnerability to Packing & Adversarial Manipulation:** Legitimate packers (e.g., UPX) raise section entropy and alter section names, which can cause false positives on benign packed tools, while adversarial header crafting can reduce static ML confidence.",
        "5. **Benign-File Distribution Mismatch:** Modern signed OS utilities (e.g., Windows 11 PE32+ binaries) were not represented in the 2016 training set; analysts must treat ML probabilities and SHAP explanations as *triage reasoning*, never as proof of malice.",
        "6. **Research & Teaching Prototype:** TriageLens is NOT a production antivirus or EDR replacement.",
        "",
    ]
    return "\n".join(lines)


def build_evaluation_markdown(metrics_report: dict[str, Any]) -> str:
    """Generate ``docs/EVALUATION.md`` summarizing tables and embedding figure links."""
    comp = metrics_report["model_comparison"]
    ablation = metrics_report["ablation"]
    unavail = metrics_report["unavailable_ablation_groups"]
    audit = metrics_report["dataset_audit"]
    best_name = metrics_report["best_model"]
    cal_m = metrics_report["best_calibrated_test_metrics"]

    lines = [
        "# TriageLens Evaluation Summary",
        "",
        "This report is auto-generated from the TriageLens training and evaluation pipeline. The held-out test split (15% stratified) was touched **only once** for final reporting after model selection and threshold tuning on the validation split.",
        "",
        "## 1. Dataset & Feature Alignment",
        "",
        f"- **Dataset:** `{Path(audit['dataset_path']).name}`",
        f"- **Rows:** {audit['raw_rows']} raw → {audit['clean_rows']} after removing {audit['duplicates_removed']} exact duplicates",
        f"- **Class Balance:** {audit['class_counts']['benign_0']} benign (0) vs. {audit['class_counts']['malicious_1']} malicious (1)",
        f"- **Aligned Reproducible Features:** {audit['selected_feature_count']} (live-extractable via `pefile`)",
        f"- **Dropped Columns ({len(audit['dropped_columns'])}):** {', '.join(f'`{c}`' for c in audit['dropped_columns'])}",
        f"- **Split Limitation:** {audit['split_limitation_note']}",
        "",
        "## 2. Model Comparison (Held-Out Test Set)",
        "",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Infer (ms/file) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comp:
        m = row["test_metrics"]
        lines.append(
            f"| {row['model']} | {m['accuracy']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['fpr']:.4f} | {m['fnr']:.4f} | "
            f"{row['train_time_sec']:.2f} | {row['inference_ms_per_file']:.4f} |"
        )

    lines += [
        "",
        f"**Selected & Calibrated Best Model (`{best_name}`, `{metrics_report['calibration_method']}`):** "
        f"Test Accuracy = `{cal_m['accuracy']:.4f}`, F1 = `{cal_m['f1']:.4f}`, "
        f"ROC-AUC = `{cal_m['roc_auc']:.4f}`, PR-AUC = `{cal_m['pr_auc']:.4f}`, "
        f"Brier Score = `{cal_m['brier_score']:.5f}` (uncalibrated Brier = `{metrics_report['best_uncalibrated_brier']:.5f}`).",
        "",
        "![Model Comparison](../reports/figures/model_comparison.png)",
        "",
        "![Confusion Matrix](../reports/figures/confusion_matrix.png)",
        "",
        "![ROC Curves](../reports/figures/roc_curves.png)",
        "",
        "![PR Curves](../reports/figures/pr_curves.png)",
        "",
        "![Calibration Curve](../reports/figures/calibration_curve.png)",
        "",
        "## 3. Feature-Group Ablation Study",
        "",
        "Only feature groups actually present in `ClaMP_Integrated-5184.csv` are ablated below:",
        "",
        "| Ablation Stage | # Features | Val F1 | Val ROC-AUC | Test F1 | Test ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ablation:
        lines.append(
            f"| {row['stage']} | {row['num_features']} | {row['val_f1']:.4f} | {row['val_roc_auc']:.4f} | "
            f"{row['test_f1']:.4f} | {row['test_roc_auc']:.4f} |"
        )

    if unavail:
        lines += [
            "",
            "### Feature Groups Not Evaluated in Ablation",
            "",
        ]
        for grp, reason in unavail.items():
            lines.append(f"- **{grp}:** {reason}")
        lines.append(
            "- *Note:* The live analyzer still extracts imports, resources, strings, and packer heuristics for analyst display, YARA context, and triage scoring."
        )

    lines += [
        "",
        "![Ablation Study](../reports/figures/ablation_study.png)",
        "",
        "## 4. Global Feature Importance & Explainability",
        "",
        "![Feature Importance](../reports/figures/feature_importance.png)",
        "",
        "![SHAP Global Summary](../reports/figures/shap_summary.png)",
        "",
        "![SHAP Mean Impact Bar](../reports/figures/shap_bar.png)",
        "",
        "> **Interpretation Note:** SHAP attributions represent *model reasoning* (how each feature shifted the predicted probability on this dataset), not proof of malice.",
        "",
        "## 5. Combined vs. Single Signal (ML vs. YARA)",
        "",
        "Because `ClaMP_Integrated-5184.csv` is a tabular PE-feature dataset without raw executable binaries, YARA rules cannot be run directly over the 5,207 CSV rows. Instead, YARA integration is evaluated separately on benign Windows system binaries and harmless synthetic PE fixtures engineered to trigger the heuristic rules (see `tests/test_scorer.py` and Phase 6).",
        "",
        "## 6. Leakage Check & Limitations",
        "",
        f"- **Cross-split Near-Duplicates (cos >= 0.9999):** {metrics_report.get('near_duplicate_cross_split_count', 0)} test rows.",
    ]
    if metrics_report.get("high_metric_warning"):
        lines.append(f"- **Warning:** {metrics_report['high_metric_warning']}")
    lines += [
        "- See [models/model_card.md](../models/model_card.md) for the complete Limitations & Responsible Use disclosure.",
        "",
    ]
    return "\n".join(lines)


def regenerate_evaluation_artifacts(cfg: AppConfig) -> dict[str, Any]:
    """Regenerate evaluation figures, ``model_card.md``, and ``docs/EVALUATION.md`` from saved artifacts."""
    metrics_path = cfg.paths.models_dir / "metrics.json"
    model_path = cfg.paths.models_dir / "model.joblib"
    test_csv = cfg.paths.processed_dir / "test.csv"

    if not metrics_path.exists() or not model_path.exists():
        raise FileNotFoundError(
            "Saved model or metrics not found. Run `triagelens train` first."
        )

    metrics_report = json.loads(metrics_path.read_text(encoding="utf-8"))
    bundle = joblib.load(model_path)
    figs_dir = cfg.paths.figures_dir
    figs_dir.mkdir(parents=True, exist_ok=True)

    # Regenerate comparison & ablation charts directly from metrics.json
    plot_confusion_matrix(
        metrics_report["best_calibrated_test_metrics"]["confusion_matrix"],
        f"{metrics_report['best_model']} (Calibrated)",
        figs_dir / "confusion_matrix.png",
    )
    plot_model_comparison(metrics_report["model_comparison"], figs_dir / "model_comparison.png")
    plot_ablation_results(
        metrics_report["ablation"],
        metrics_report.get("unavailable_ablation_groups", {}),
        figs_dir / "ablation_study.png",
    )
    plot_feature_importance(
        bundle["raw_best_model"],
        bundle["feature_names"],
        metrics_report["best_model"],
        figs_dir / "feature_importance.png",
    )

    # If processed test split & saved model bundle exist, also regenerate calibration curve
    if test_csv.exists():
        test_df = pd.read_csv(test_csv)
        label_col = metrics_report["dataset_audit"]["label_column"]
        feature_names = bundle["feature_names"]
        if label_col in test_df.columns and all(f in test_df.columns for f in feature_names):
            X_test = test_df[feature_names]
            y_test = test_df[label_col].to_numpy(dtype=int)
            raw_probs = bundle["raw_best_model"].predict_proba(X_test)[:, 1]
            cal_probs = bundle["calibrated_model"].predict_proba(X_test)[:, 1]
            plot_calibration_curve(
                y_test,
                raw_probs,
                cal_probs,
                metrics_report["best_model"],
                figs_dir / "calibration_curve.png",
            )
            if "all_models" in bundle:
                probs_map = {
                    name: mdl.predict_proba(X_test)[:, 1]
                    for name, mdl in bundle["all_models"].items()
                }
                probs_map[f"{metrics_report['best_model']} (Calibrated)"] = cal_probs
                plot_roc_and_pr_curves(
                    y_test,
                    probs_map,
                    figs_dir / "roc_curves.png",
                    figs_dir / "pr_curves.png",
                )

            try:
                from triagelens.models.explain import generate_global_shap_plots

                generate_global_shap_plots(
                    raw_model=bundle["raw_best_model"],
                    X_sample=X_test,
                    feature_names=feature_names,
                    figures_dir=figs_dir,
                    seed=cfg.random_seed,
                )
            except Exception as exc:
                logger.warning("Could not regenerate global SHAP plots: %s", exc)

    # Rewrite markdown reports
    (cfg.paths.models_dir / "model_card.md").write_text(
        build_model_card_markdown(metrics_report), encoding="utf-8"
    )
    docs_dir = cfg.paths.root / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    (docs_dir / "EVALUATION.md").write_text(
        build_evaluation_markdown(metrics_report), encoding="utf-8"
    )

    logger.info("Regenerated evaluation plots and reports in %s", figs_dir)
    return metrics_report
