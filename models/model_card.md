# TriageLens Model Card

- **Generated:** 2026-12-02 19:59 UTC
- **Selected Model:** `RandomForest` (with probability calibration: `isotonic`)
- **Primary Dataset:** `ClaMP_Integrated-5184.csv` (5210 raw rows, 5207 deduplicated rows)
- **Reproducible Features Used:** 59 (dropped 10 non-reproducible or zero-variance columns)
- **Random Seed:** `42`

## 1. Held-Out Test Performance (Best Calibrated Model)

| Metric | Value |
|---|---|
| Accuracy | 0.9910 |
| Precision | 0.9878 |
| Recall | 0.9951 |
| F1 Score | 0.9915 |
| ROC-AUC | 0.9968 |
| PR-AUC | 0.9967 |
| False Positive Rate (FPR) | 0.0134 |
| False Negative Rate (FNR) | 0.0049 |
| Brier Score (calibrated) | 0.00671 |

## 2. Validation-Selected Operating Points

| Operating Mode | Threshold | Val Recall | Val FPR | Val F1 |
|---|---|---|---|---|
| `balanced` | 0.3300 | 0.9975 | 0.0161 | 0.9915 |
| `high_recall` | 0.9200 | 0.9510 | 0.0027 | 0.9737 |
| `low_false_positives` | 0.2050 | 0.9975 | 0.0188 | 0.9903 |

## 3. Feature-Group Ablation Summary

| Stage | Features | Test F1 | Test ROC-AUC |
|---|---|---|---|
| (a) Header only | 52 | 0.9878 | 0.9985 |
| (b) + Sections & Entropy | 59 | 0.9926 | 0.9992 |

**Feature groups NOT evaluated in ablation (absent from dataset):**
- `imports`: Dataset contains no 'imports' columns; this group cannot be evaluated in ablation on this dataset (still extracted live for display/triage).
- `strings`: Dataset contains no 'strings' columns; this group cannot be evaluated in ablation on this dataset (still extracted live for display/triage).

## 4. Data Leakage & Split Diagnostics

- **Split Strategy:** Dataset does not include raw compile timestamps (only binary CreationYear validity) or malware family labels; therefore, only stratified random splitting (70/15/15) could be performed. Time-based and family-grouped splits are noted as a limitation.
- **Cross-split Near-Duplicates:** 283 held-out test rows have cosine similarity >= 0.9999 to at least one training row (after removing 3 exact duplicates).
- **Single-Feature Perfect Predictor Warnings:** None triggered (no single feature exceeded the 0.995 ROC-AUC threshold).
- **High-Metric Leakage Caution:** Test ROC-AUC (0.9968) or Accuracy (0.9910) is near 1.00. In public PE datasets like ClaMP without family-grouped or temporal splits, high scores can reflect similar malware variants spanning train/test splits and distribution differences between benign OS binaries and malware samples rather than real-world zero-day accuracy.

## 5. Limitations & Responsible Use (Mandatory Disclosure)

1. **Dataset Age and Bias:** `ClaMP_Integrated-5184.csv` was collected circa 2015–2016 and consists overwhelmingly of 32-bit Windows PE files. Modern 64-bit Windows 10/11 executables differ significantly in linker versions, ASLR/CFG flags, and section layout (distribution shift).
2. **Possible Train/Test Leakage in Public Datasets:** Without malware family labels or compile-time splits, variants from the same malware family can appear in both training and test splits, inflating offline test metrics relative to zero-day performance.
3. **Static-Only Visibility (No Dynamic Behavior):** TriageLens never executes samples. Runtime behaviors such as C2 communication, process hollowing, or delayed decryption are invisible to static header inspection.
4. **Vulnerability to Packing & Adversarial Manipulation:** Legitimate packers (e.g., UPX) raise section entropy and alter section names, which can cause false positives on benign packed tools, while adversarial header crafting can reduce static ML confidence.
5. **Benign-File Distribution Mismatch:** Modern signed OS utilities (e.g., Windows 11 PE32+ binaries) were not represented in the 2016 training set; analysts must treat ML probabilities and SHAP explanations as *triage reasoning*, never as proof of malice.
6. **Research & Teaching Prototype:** TriageLens is NOT a production antivirus or EDR replacement.
