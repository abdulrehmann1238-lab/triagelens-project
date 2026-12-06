# TriageLens — 5-Minute Live Demo Script

Use this script for a crisp, confident 5-minute viva or classroom presentation. Everything runs **100% offline** using only benign files.

---

## Pre-Demo Checklist (2 minutes before presenting)

1. Open a terminal in `c:\Users\nn\triagelens` and activate `.venv`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Verify status and tests pass quickly:
   ```powershell
   triagelens info
   ```
3. Start the Streamlit dashboard in a second terminal tab:
   ```powershell
   streamlit run src/triagelens/app/streamlit_app.py
   ```
4. Keep `C:\Windows\System32\notepad.exe` (benign) and a plain `.txt` file ready to upload, plus `reports/samples/notepad.exe_report.html` ready in a browser tab as a visual backup.

---

## Minute-by-Minute Walkthrough

### Minute 0:00 – 0:45 — Problem & Architecture
- **Click:** Open the **About / Responsible Use** page in Streamlit.
- **Say:**
  > "Security analysts reviewing unknown Windows executables usually jump across separate tools—PE viewers, entropy checkers, string tools, and YARA—while ML detectors act like black boxes. TriageLens unifies static PE inspection, calibrated ML, plain-English SHAP explanations, heuristic packer scoring, and optional YARA rules in one safe, offline pipeline. Crucially, TriageLens is **static-only**: it only reads binary bytes and never executes or loads any sample."

### Minute 0:45 – 2:15 — Live Single-File Analysis (Dashboard)
- **Click:** Navigate to **Analyze** in the sidebar.
- **Click:** Drag and drop `C:\Windows\System32\notepad.exe` and click **Analyze File Statically**.
- **Point out while showing results:**
  1. **Verdict card & probability gauge:** `Likely Benign` (`0.0%` calibrated ML probability), computed in under a second once the model is loaded.
  2. **Top-8 SHAP bar chart & plain-English sentences:** Show how security mitigations (`OH_DLLchar2` DEP, `OH_DLLchar0` ASLR), version metadata (`fileinfo`), and a valid `CheckSum` pushed the model toward benign—explicitly noting this is *model reasoning*, not proof.
  3. **PE Sections & Entropy tab:** Show normal section entropies and permissions (`R-X` for `.text`, no RWX sections).
  4. **Imports, Strings & Resources tab:** Point out that even though the ClaMP training CSV has header/entropy features only, TriageLens still extracts live imports (50 DLLs), curated API indicators, strings, and resources for analyst context and the packer heuristic score.
  5. **YARA & Packer tab:** Show the graceful YARA status (works whether installed or not) and transparent additive `packer_suspicion_score`.
  6. **Download HTML Report button:** Click to download and open the offline self-contained HTML report in a new browser tab.

### Minute 2:15 – 3:00 — Safety & Edge-Case Handling + Operating Modes
- **Click:** In the sidebar, switch **Operating Threshold Mode** between *Default*, *High Recall*, and *Low False Positives* and explain they are tuned strictly on the validation set.
- **Click:** Upload a plain `.txt` file (or run `triagelens analyze README.md` in the terminal) to demonstrate clean `Inconclusive` handling with zero crashes.
- **Say:**
  > "Notice uploaded files are copied into an isolated temporary `.bin` file with a random name and deleted immediately in a `finally` block—never saved with an executable extension."

### Minute 3:00 – 4:15 — Honest Model Evaluation & Limitations
- **Click:** Navigate to **Model Performance** in the sidebar.
- **Walk through:**
  1. **Model comparison table:** Logistic Regression (`0.9633` F1) vs. Random Forest (`0.9926` F1) vs. LightGBM (`0.9915` F1), plus calibrated Random Forest (`0.9968` ROC-AUC, `0.00671` Brier score).
  2. **Tabs:** Briefly click **ROC & PR Curves**, **Calibration & Ablation**, and **Global SHAP**.
  3. **Honest scientific rigor (high marks in a viva!):**
     - Point to the **Ablation** note: only `header` and `sections_entropy` exist in ClaMP; `imports` and `strings` could not be ablated on this CSV.
     - Point to the **Leakage Disclosure banner**: `283 / 782` test rows have cosine similarity >= 0.9999 to training rows, and ClaMP lacks family/time columns—explaining why offline accuracy (~99%) overestimates real-world zero-day performance.

### Minute 4:15 – 5:00 — CLI, Batch Mode & Wrap-Up
- **Switch to terminal** and run:
  ```powershell
  triagelens analyze C:\Windows\System32\notepad.exe --report both
  pytest -q
  ```
- **Say:**
  > "Everything is reproducible via `triagelens train`, `analyze`, `batch`, `evaluate`, and `pytest` (37 automated tests). TriageLens demonstrates how transparent feature alignment, probability calibration, SHAP explainability, and honest limitation reporting make static ML genuinely usable for human-in-the-loop triage."
