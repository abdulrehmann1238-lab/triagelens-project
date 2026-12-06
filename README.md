# TriageLens — Explainable Static Malware Triage Pipeline

> **Safety Notice:** Static analysis only. TriageLens never executes, loads as code, or imports analyzed files. Do not run unknown files.

**TriageLens** is a lightweight, open-source static analysis triage tool for Windows Portable Executable (PE) files (`.exe`, `.dll`, `.sys`). It unifies **PE structural feature extraction** (`pefile`), **optional YARA rule matching**, **calibrated machine learning** (Logistic Regression, Random Forest, LightGBM), **SHAP plain-English explanations**, and **packer heuristics** into one transparent workflow accessible via a **CLI**, a **Streamlit web dashboard**, and **offline HTML/JSON reports**.

---

## Motivation & Problem Gap

- Junior analysts and small security teams normally juggle separate tools (PE viewers, entropy calculators, string extractors, YARA) during first-pass triage.
- Black-box ML detectors emit a bare probability (`0.93`) without explaining *why*, preventing human verification.
- Public tabular PE datasets often contain external-tool columns or near-duplicate samples that silently inflate offline metrics if not audited honestly.

TriageLens addresses these gaps with strict train/live feature alignment, probability calibration, top-8 plain-English SHAP explanations, transparent rule+ML scoring, and honest leakage/limitation reporting.

---

## Architecture

```mermaid
flowchart LR
    A["Windows PE File (read-only bytes)"] --> B["Safety Guardrails\n(<=50 MB, MZ/PE check, temp .bin)"]
    B --> C["Static PE Extractor (pefile)\nHeaders, Sections, Entropy,\nImports, Strings, Resources"]
    B --> D["Optional YARA Engine\n(graceful fallback if absent)"]
    C --> E["Schema Alignment\n(59 ClaMP-reproducible features)"]
    C --> F["Heuristic Packer Score\n(0.0 - 1.0) & Analyst Facts"]
    E --> G["Calibrated ML Classifier\n(RandomForest / LightGBM / LogReg)"]
    E --> H["SHAP TreeExplainer\n(Top-8 Plain-English Reasons)"]
    G --> I["Transparent Triage Scorer"]
    H --> I
    D --> I
    F --> I
    I --> J["CLI / Streamlit Dashboard /\nOffline HTML & JSON Reports"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete data-flow breakdown and [docs/FEATURES.md](docs/FEATURES.md) for the full feature dictionary.

---

## Installation (Under 10 Commands)

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Optional YARA Support
```bash
pip install -r requirements-optional.txt
```
*(If `yara-python` is not installed, TriageLens automatically disables YARA with a clear notice and continues operating normally.)*

---

## Quick Start

1. **Place the dataset** (`ClaMP_Integrated-5184.csv`) in `data/raw/ClaMP_Integrated-5184.csv` (see [data/README_DATA.md](data/README_DATA.md)).
2. **Train and evaluate models** (produces `models/model.joblib`, `feature_schema.json`, `metrics.json`, `model_card.md`, `docs/EVALUATION.md`, and all plots in `reports/figures/`):
   ```bash
   triagelens train --data data/raw/ClaMP_Integrated-5184.csv
   ```
3. **Analyze a benign Windows PE file** and save offline HTML + JSON reports:
   ```bash
   triagelens analyze C:\Windows\System32\notepad.exe --report both
   ```
4. **Batch-analyze a folder** of PE files into a risk-sorted CSV:
   ```bash
   triagelens batch C:\Windows\System32 --csv reports/batch_summary.csv
   ```
5. **Launch the 4-page Streamlit web dashboard** (offline, telemetry disabled):
   ```bash
   streamlit run src/triagelens/app/streamlit_app.py
   ```
6. **Run the automated test suite** or inspect system status:
   ```bash
   pytest -q
   triagelens info
   ```

*(You can also use `python tasks.py [setup|train|evaluate|test|app|info]` or `Makefile` targets.)*

---

## Evaluation Highlights (ClaMP Integrated, Held-Out Test Set)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| LogisticRegression | 0.9616 | 0.9610 | 0.9657 | 0.9633 | 0.9945 | 0.9947 |
| RandomForest | 0.9923 | 0.9926 | 0.9926 | 0.9926 | 0.9992 | 0.9993 |
| LightGBM | 0.9910 | 0.9878 | 0.9951 | 0.9915 | 0.9997 | 0.9997 |
| **Calibrated Best (RandomForest, Isotonic)** | **0.9910** | **0.9878** | **0.9951** | **0.9915** | **0.9968** | **0.9945** |

- **Ablation:** Evaluated on the two feature groups present in ClaMP: `(a) Header only` (52 features, Test F1 = `0.9878`, AUC = `0.9985`) → `(b) + Sections & Entropy` (59 features, Test F1 = `0.9926`, AUC = `0.9992`). `imports` and `strings` are absent from `ClaMP_Integrated-5184.csv` and therefore could not be ablated (still extracted live for display and packer heuristics).
- **Honest Leakage Note:** 283/782 held-out test rows have cosine similarity >= 0.9999 to a training row, and ClaMP lacks malware family labels or raw compile timestamps for grouped/temporal splitting. See [docs/EVALUATION.md](docs/EVALUATION.md) and [models/model_card.md](models/model_card.md).

---

## Dashboard Screenshots (Placeholders)

- `![Analyze Page](reports/figures/screenshot_analyze.png)` *(capture after launching Streamlit)*
- `![Model Performance Page](reports/figures/screenshot_performance.png)` *(capture after launching Streamlit)*

---

## Repository Structure

```
triagelens/
├── configs/config.yaml              # Paths, safety limits, model & triage thresholds
├── data/                            # Raw CSV (gitignored), processed splits, README_DATA.md
├── docs/                            # ARCHITECTURE.md, FEATURES.md, EVALUATION.md, REPORT_OUTLINE.md, VIVA_QA.md
├── models/                          # model.joblib, feature_schema.json, metrics.json, model_card.md
├── notebooks/01_eda.ipynb           # Exploratory dataset inspection notebook
├── reports/                         # dataset_columns.txt, figures/*.png, samples/*.html|json
├── rules/triagelens_basic.yar       # Starter defensive heuristic YARA rules
├── scripts/packing_experiment.py    # Optional UPX packing robustness script (benign files only)
├── src/triagelens/                  # Core package (safety, features, data, models, rules, triage, report, cli, app)
├── tests/                           # pytest suite (safety, features, schema, predict, explain, scorer, reports, UI)
├── DEMO.md                          # 5-minute viva / presentation demo script
├── Makefile & tasks.py              # Reproducible workflow runners
└── requirements.txt / requirements-optional.txt
```

---

## Responsible Use & Limitations

- **Defensive, Static-Only Design:** TriageLens reads binary bytes only; it never executes, loads, or imports samples, and contains no malware, exploit, or evasion code.
- **Handling Malware Samples:** No malware is bundled or auto-downloaded. If you later test real malware samples for academic research, obtain them legally from a reputable research archive and run TriageLens strictly inside an isolated, snapshotted VM with networking disabled.
- **Limitations:** Trained on the ~2015–2016 ClaMP PE-header dataset (mostly 32-bit PEs), vulnerable to distribution shift on modern 64-bit OS binaries and false positives on legitimately packed software (e.g., UPX), and blind to dynamic runtime behavior. TriageLens is a research/teaching triage aid, not a production antivirus.

---

## License

Released under the [MIT License](LICENSE).
