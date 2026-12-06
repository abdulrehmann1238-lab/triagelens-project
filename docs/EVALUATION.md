# TriageLens Evaluation Summary

This report is auto-generated from the TriageLens training and evaluation pipeline. The held-out test split (15% stratified) was touched **only once** for final reporting after model selection and threshold tuning on the validation split.

## 1. Dataset & Feature Alignment

- **Dataset:** `ClaMP_Integrated-5184.csv`
- **Rows:** 5210 raw → 5207 after removing 3 exact duplicates
- **Class Balance:** 2488 benign (0) vs. 2719 malicious (1)
- **Aligned Reproducible Features:** 59 (live-extractable via `pefile`)
- **Dropped Columns (10):** `FH_char1`, `FH_char11`, `FH_char13`, `SectionAlignment`, `FileAlignment`, `OH_DLLchar5`, `OH_DLLchar6`, `OH_DLLchar10`, `packer`, `packer_type`
- **Split Limitation:** Dataset does not include raw compile timestamps (only binary CreationYear validity) or malware family labels; therefore, only stratified random splitting (70/15/15) could be performed. Time-based and family-grouped splits are noted as a limitation.

## 2. Model Comparison (Held-Out Test Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Train (s) | Infer (ms/file) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9616 | 0.9610 | 0.9657 | 0.9633 | 0.9945 | 0.9947 | 0.0428 | 0.0343 | 10.80 | 0.0034 |
| RandomForest | 0.9923 | 0.9926 | 0.9926 | 0.9926 | 0.9992 | 0.9993 | 0.0080 | 0.0074 | 7.09 | 0.0651 |
| LightGBM | 0.9910 | 0.9878 | 0.9951 | 0.9915 | 0.9997 | 0.9997 | 0.0134 | 0.0049 | 15.55 | 0.0070 |

**Selected & Calibrated Best Model (`RandomForest`, `isotonic`):** Test Accuracy = `0.9910`, F1 = `0.9915`, ROC-AUC = `0.9968`, PR-AUC = `0.9967`, Brier Score = `0.00671` (uncalibrated Brier = `0.01118`).

![Model Comparison](../reports/figures/model_comparison.png)

![Confusion Matrix](../reports/figures/confusion_matrix.png)

![ROC Curves](../reports/figures/roc_curves.png)

![PR Curves](../reports/figures/pr_curves.png)

![Calibration Curve](../reports/figures/calibration_curve.png)

## 3. Feature-Group Ablation Study

Only feature groups actually present in `ClaMP_Integrated-5184.csv` are ablated below:

| Ablation Stage | # Features | Val F1 | Val ROC-AUC | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| (a) Header only | 52 | 0.9779 | 0.9976 | 0.9878 | 0.9985 |
| (b) + Sections & Entropy | 59 | 0.9902 | 0.9997 | 0.9926 | 0.9992 |

### Feature Groups Not Evaluated in Ablation

- **imports:** Dataset contains no 'imports' columns; this group cannot be evaluated in ablation on this dataset (still extracted live for display/triage).
- **strings:** Dataset contains no 'strings' columns; this group cannot be evaluated in ablation on this dataset (still extracted live for display/triage).
- *Note:* The live analyzer still extracts imports, resources, strings, and packer heuristics for analyst display, YARA context, and triage scoring.

![Ablation Study](../reports/figures/ablation_study.png)

## 4. Global Feature Importance & Explainability

![Feature Importance](../reports/figures/feature_importance.png)

![SHAP Global Summary](../reports/figures/shap_summary.png)

![SHAP Mean Impact Bar](../reports/figures/shap_bar.png)

> **Interpretation Note:** SHAP attributions represent *model reasoning* (how each feature shifted the predicted probability on this dataset), not proof of malice.

## 5. Combined vs. Single Signal (ML vs. YARA)

Because `ClaMP_Integrated-5184.csv` is a tabular PE-feature dataset without raw executable binaries, YARA rules cannot be run directly over the 5,207 CSV rows. Instead, YARA integration is evaluated separately on benign Windows system binaries and harmless synthetic PE fixtures engineered to trigger the heuristic rules (see `tests/test_scorer.py` and Phase 6).

## 6. Leakage Check & Limitations

- **Cross-split Near-Duplicates (cos >= 0.9999):** 283 test rows.
- **Warning:** Test ROC-AUC (0.9968) or Accuracy (0.9910) is near 1.00. In public PE datasets like ClaMP without family-grouped or temporal splits, high scores can reflect similar malware variants spanning train/test splits and distribution differences between benign OS binaries and malware samples rather than real-world zero-day accuracy.
- See [models/model_card.md](../models/model_card.md) for the complete Limitations & Responsible Use disclosure.
