# TriageLens UPX Packing Robustness Experiment

**Status:** Skipped cleanly (UPX binary (`upx`) not found on PATH.)

## Why This Experiment Matters

Static malware classifiers rely heavily on PE section names, section entropies (`E_text`, `E_file`), and optional header structure. Packing a **benign** executable with the standard open-source **UPX** compressor typically:

1. Replaces standard section names (`.text`, `.data`) with `UPX0`/`UPX1` (increasing `sus_sections`).
2. Raises overall and executable-section Shannon entropy above `7.0` bits/byte.
3. Strips or compresses the static import table down to a small `LoadLibrary`/`GetProcAddress` stub.

As a result, static ML models often increase their predicted malice probability on *legitimately packed benign software*, creating false positives.

## How to Run Once UPX Is Installed

1. Install UPX from the official release page (`https://upx.github.io/`) or via `winget install UPX.UPX` / `choco install upx` / `apt install upx-ucl`.
2. Verify `upx --version` works in your terminal.
3. Re-run:
   ```bash
   python scripts/packing_experiment.py --source-dir "C:\Windows\System32" --limit 25
   ```

## Recommended Mitigations for Packed Benign Binaries

- Treat `packer_suspicion_score` as an indicator that **static features are obscured**, prompting unpacking (e.g., `upx -d`) or dynamic sandbox inspection rather than automatic blocking.
- Combine static triage with code-signing verification (Authenticode) and software allowlisting in production SOC workflows.
- Augment future training datasets with legitimately packed benign utilities so the classifier does not equate high entropy alone with malice.
