# TriageLens Dataset Guide

TriageLens trains its machine-learning models on a **public tabular PE-header malware dataset** so that no live malware binaries need to be downloaded or stored.

## Primary Dataset: ClaMP (Classification of Malware with PE Headers)

- **Expected path:** `data/raw/ClaMP_Integrated-5184.csv`
- **Source:** ClaMP Integrated dataset (Kumar et al., 2016), publicly available via GitHub (`urwithajit9/ClaMP`) or Kaggle ("ClaMP Malware Detection Dataset").
- **Contents:** 5,210 rows (2,488 benign, 2,722 malicious) with 69 PE header / derived features and binary label `class` (`0 = benign`, `1 = malicious`).

### Placement Instructions

1. Download `ClaMP_Integrated-5184.csv` from a public research mirror (GitHub or Kaggle).
2. Place the CSV file in `data/raw/ClaMP_Integrated-5184.csv` (or pass a custom path using `triagelens train --data <path>`).
3. Run `triagelens train` to inspect columns, align reproducible features, clean and split the data, and train the models.

### Important Note on Feature Scope

`ClaMP_Integrated-5184.csv` contains **PE header and derived section/file entropy features** only (it does not contain raw import-table or string-extraction columns, and its `packer`/`packer_type` columns come from an external PEiD signature database). TriageLens therefore:

1. Trains the ML model strictly on columns that `pefile` can reproduce identically on live PE files.
2. Drops non-reproducible external-tool columns (`packer`, `packer_type`) and logs every dropped column.
3. Still extracts imports, strings, resources, and heuristic packer scores during live analysis for analyst inspection, YARA context, and the triage verdict.
