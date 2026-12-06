# TriageLens Architecture & Data Flow

This document explains how TriageLens processes Windows PE files statically from raw bytes to an explainable triage verdict and offline report.

## 1. End-to-End Inference Pipeline

```mermaid
flowchart TD
    IN["Input File / Streamlit Upload"] --> TEMP["managed_temp_sample()\n(uploads saved to random .bin,\ndeleted in finally)"]
    TEMP --> SAFE["safety.validate_pe_file()\n(size <= 50 MB, non-empty,\nMZ magic + PE\\0\\0 check)"]
    SAFE -- Invalid / Oversize --> INC["Verdict: Inconclusive\n(clean message, no crash)"]
    SAFE -- Valid PE --> EXT["features/pe_features.py\n(pefile in-memory binary parse)"]
    SAFE -- Valid PE --> YARA["rules/yara_engine.py\n(optional .yar scan;\ngraceful fallback if absent)"]

    EXT --> SCHEMA["features/schema.py\nalign_features_to_schema()\n(59 ClaMP columns; missing -> 0 + warn)"]
    EXT --> PACKER["Packer Heuristic Scorer\n(0.0–1.0 additive rules)"]
    EXT --> FACTS["Analyst Facts\n(sections, imports, API groups,\nstrings, resources, hashes)"]

    SCHEMA --> ML["models/predict.py\nCalibrated Classifier\n(p in [0, 1])"]
    SCHEMA --> SHAP["models/explain.py\nSHAP TreeExplainer\n(top-8 plain-English reasons;\nimportance fallback)"]

    ML --> SCORER["triage/scorer.py\ncompute_triage_verdict()\n(Malicious / Suspicious /\nLikely Benign / Inconclusive)"]
    SHAP --> SCORER
    YARA --> SCORER
    PACKER --> SCORER
    FACTS --> SCORER

    SCORER --> OUT1["Typer CLI\n(analyze / batch CSV)"]
    SCORER --> OUT2["Streamlit Dashboard\n(4 interactive pages)"]
    SCORER --> OUT3["report/builder.py\nOffline HTML & JSON Reports"]
```

## 2. Training & Evaluation Pipeline (Anti-Leakage Design)

```mermaid
flowchart LR
    RAW["data/raw/ClaMP_Integrated-5184.csv"] --> LOAD["data/loader.py\nColumn Audit + Label Norm\n+ Exact Deduplication"]
    LOAD --> ALIGN["features/schema.py\nKeep 59 Reproducible Columns\nDrop 10 (PEiD + Zero-Var)"]
    ALIGN --> SPLIT["data/split.py\nStratified 70 / 15 / 15 Split\n(fixed seed = 42)"]
    SPLIT --> FIT["Fit Imputation & Clipping\n(X_train ONLY)"]
    FIT --> TRAIN["models/train.py\nLogReg / RF / LightGBM\n(RandomizedSearchCV on X_train)"]
    TRAIN --> VAL["Model Selection &\nThreshold Tuning\n(X_val ONLY)"]
    VAL --> CAL["CalibratedClassifierCV\n(Isotonic, 5-fold on X_train)"]
    CAL --> TEST["Final Held-Out Evaluation\n(X_test TOUCHED ONCE)"]
    TEST --> ART["Artifacts:\nmodel.joblib, feature_schema.json,\nmetrics.json, model_card.md,\nreports/figures/*.png"]
```

## 3. Module Responsibilities

| Module | Responsibility |
|---|---|
| `config.py` | Loads typed configuration from `configs/config.yaml`, resolves cross-platform `pathlib` paths, configures structured logging. |
| `safety.py` | Enforces max file size (50 MB), rejects empty/non-PE files, hashes streams in binary mode, manages `.bin` temp uploads, and prevents any code execution. |
| `features/entropy.py` | Byte-level Shannon entropy (`0.0–8.0`), 16-bin coarse byte histogram, and embedded-PE magic detection inside resource payloads. |
| `features/strings_features.py` | Bounded (2 MB cap) ASCII string extraction and regex counts for URLs, IPs, registry paths, and executable names. |
| `features/pe_features.py` | Extracts all 59 ClaMP-aligned features plus extended live facts (imports, curated API indicator groups, resources, sections, and transparent `packer_suspicion_score`). |
| `features/schema.py` | Intersects dataset columns with live-reproducible features, logs dropped columns, persists `feature_schema.json`, and aligns inference inputs. |
| `data/loader.py` & `split.py` | Inspects columns (`reports/dataset_columns.txt`), normalizes labels to `0/1`, deduplicates, checks leakage (single-feature AUC + near-duplicates), and produces stratified splits. |
| `models/train.py` & `evaluate.py` | Trains LogReg/RF/LightGBM, calibrates probabilities, selects validation operating points, runs available-group ablation, and exports figures/model card. |
| `models/explain.py` | Runs SHAP `TreeExplainer` for global plots and local top-8 plain-English attributions with a safe importance fallback. |
| `rules/yara_engine.py` | Compiles `rules/*.yar` via optional `yara-python`; degrades cleanly to disabled state when uninstalled. |
| `triage/scorer.py` | Transparent rule engine combining calibrated `p`, YARA matches, `packer_suspicion_score`, and parse warnings into `TriageResult`. |
| `report/builder.py` | Renders offline self-contained Jinja2 HTML and structured JSON reports (zero external CDN links, zero embedded sample bytes). |
| `cli.py` & `app/streamlit_app.py` | User-facing interfaces (`analyze`, `batch`, `train`, `evaluate`, `info`, and the 4-page web dashboard). |
