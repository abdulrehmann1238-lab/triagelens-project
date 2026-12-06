"""UPX Packing Robustness Experiment for TriageLens (Phase 9 / Section 9.4).

Evaluates how standard UPX compression of *benign* Windows PE files shifts static
entropy, heuristic packer scores, calibrated ML probabilities, and final triage
verdicts.

Safety & Scope:
- Runs strictly on benign PE files copied into a temporary workspace (never
  modifies originals, never executes packed or unpacked binaries).
- Uses only the standard external ``upx`` binary if installed on PATH.
- If ``upx`` is not installed, skips gracefully with exit code 0 and writes a
  clear explanation to ``reports/packing_experiment.md``.

Usage:
    python scripts/packing_experiment.py --source-dir C:\\Windows\\System32 --limit 25
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from triagelens.config import load_config
from triagelens.models.predict import ModelPredictor
from triagelens.rules.yara_engine import YaraEngine
from triagelens.triage.scorer import analyze_pe_file


def _find_benign_pe_candidates(source_dir: Path, limit: int, max_bytes: int = 5 * 1024 * 1024) -> list[Path]:
    """Select small benign .exe files from ``source_dir`` without executing them."""
    candidates: list[Path] = []
    if not source_dir.exists():
        return candidates
    for path in sorted(source_dir.glob("*.exe")):
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
            if size < 4096 or size > max_bytes:
                continue
            with path.open("rb") as h:
                if h.read(2) != b"MZ":
                    continue
            candidates.append(path)
        except OSError:
            continue
        if len(candidates) >= limit * 2:
            break
    return candidates


def _write_skip_report(report_path: Path, reason: str) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    content = f"""# TriageLens UPX Packing Robustness Experiment

**Status:** Skipped cleanly ({reason})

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
   python scripts/packing_experiment.py --source-dir "C:\\Windows\\System32" --limit 25
   ```

## Recommended Mitigations for Packed Benign Binaries

- Treat `packer_suspicion_score` as an indicator that **static features are obscured**, prompting unpacking (e.g., `upx -d`) or dynamic sandbox inspection rather than automatic blocking.
- Combine static triage with code-signing verification (Authenticode) and software allowlisting in production SOC workflows.
- Augment future training datasets with legitimately packed benign utilities so the classifier does not equate high entropy alone with malice.
"""
    report_path.write_text(content, encoding="utf-8")


def _plot_packing_shift(df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    # Panel 1: ML probability before vs after UPX
    ax1 = axes[0]
    ax1.scatter(df["orig_prob"], df["packed_prob"], color="#2563eb", alpha=0.85, edgecolors="white", s=55)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="No Change (y = x)")
    ax1.set_xlim(-0.03, 1.03)
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_xlabel("Original Benign ML Probability", fontweight="bold")
    ax1.set_ylabel("UPX-Packed ML Probability", fontweight="bold")
    ax1.set_title("ML Probability Shift After UPX Packing", fontweight="bold")
    ax1.legend(loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Overall file entropy before vs after UPX
    ax2 = axes[1]
    x = range(len(df))
    ax2.plot(x, df["orig_entropy"], "o-", color="#16a34a", label="Original Benign")
    ax2.plot(x, df["packed_entropy"], "s-", color="#dc2626", label="UPX-Packed")
    ax2.axhline(7.0, color="#64748b", linestyle=":", lw=1.2, label="Entropy 7.0 Reference")
    ax2.set_ylim(0, 8.3)
    ax2.set_xlabel("Benign Sample Index", fontweight="bold")
    ax2.set_ylabel("Overall Shannon Entropy (0–8)", fontweight="bold")
    ax2.set_title("File Entropy Shift After UPX Packing", fontweight="bold")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def run_experiment(source_dir: Path, limit: int = 25) -> int:
    cfg = load_config()
    report_md = cfg.paths.reports_dir / "packing_experiment.md"
    csv_out = cfg.paths.reports_dir / "packing_experiment_results.csv"
    fig_out = cfg.paths.figures_dir / "packing_robustness.png"

    upx_bin = shutil.which("upx")
    if not upx_bin:
        msg = "UPX binary (`upx`) not found on PATH."
        print(f"[SKIP] {msg} Writing guidance note to {report_md}.")
        _write_skip_report(report_md, msg)
        return 0

    candidates = _find_benign_pe_candidates(source_dir, limit=limit)
    if not candidates:
        msg = f"No eligible benign PE files found in {source_dir}."
        print(f"[SKIP] {msg}")
        _write_skip_report(report_md, msg)
        return 0

    predictor = ModelPredictor.from_config(cfg)
    yara_engine = YaraEngine(cfg.paths.rules_dir)
    rows: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="triagelens_upx_") as tmp:
        tmp_dir = Path(tmp)
        for src in candidates:
            if len(rows) >= limit:
                break
            orig_copy = tmp_dir / f"orig_{src.name}"
            packed_copy = tmp_dir / f"packed_{src.name}"
            shutil.copy2(src, orig_copy)
            shutil.copy2(src, packed_copy)

            proc = subprocess.run(
                [upx_bin, "-q", "--force", str(packed_copy)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode != 0:
                continue

            res_orig = analyze_pe_file(orig_copy, cfg=cfg, predictor=predictor, yara_engine=yara_engine, display_name=src.name)
            res_pack = analyze_pe_file(packed_copy, cfg=cfg, predictor=predictor, yara_engine=yara_engine, display_name=f"upx_{src.name}")

            if res_orig.ml_probability is None or res_pack.ml_probability is None:
                continue

            rows.append(
                {
                    "filename": src.name,
                    "orig_prob": round(res_orig.ml_probability, 4),
                    "packed_prob": round(res_pack.ml_probability, 4),
                    "delta_prob": round(res_pack.ml_probability - res_orig.ml_probability, 4),
                    "orig_entropy": round(float(res_orig.facts.get("overall_entropy", 0.0)), 4),
                    "packed_entropy": round(float(res_pack.facts.get("overall_entropy", 0.0)), 4),
                    "orig_packer_score": round(res_orig.packer_score, 4),
                    "packed_packer_score": round(res_pack.packer_score, 4),
                    "orig_verdict": res_orig.verdict,
                    "packed_verdict": res_pack.verdict,
                }
            )

    if not rows:
        msg = f"UPX could not compress any candidate binaries from {source_dir} (many modern Windows system binaries use CFG/signatures incompatible with UPX)."
        print(f"[SKIP] {msg}")
        _write_skip_report(report_md, msg)
        return 0

    df = pd.DataFrame(rows)
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_out, index=False)
    _plot_packing_shift(df, fig_out)

    orig_fp = int((df["orig_verdict"].isin(["Malicious", "Suspicious"])).sum())
    packed_fp = int((df["packed_verdict"].isin(["Malicious", "Suspicious"])).sum())

    summary_md = f"""# TriageLens UPX Packing Robustness Experiment Results

- **Benign PE Samples Evaluated:** {len(df)} (source: `{source_dir}`)
- **Mean ML Probability (Original -> UPX-Packed):** `{df['orig_prob'].mean():.4f}` -> `{df['packed_prob'].mean():.4f}` (mean shift `{df['delta_prob'].mean():+.4f}`)
- **Mean File Entropy (Original -> UPX-Packed):** `{df['orig_entropy'].mean():.2f}` -> `{df['packed_entropy'].mean():.2f}`
- **Mean Packer Suspicion Score:** `{df['orig_packer_score'].mean():.2f}` -> `{df['packed_packer_score'].mean():.2f}`
- **Flagged Suspicious/Malicious (False Positives):** {orig_fp}/{len(df)} original vs. {packed_fp}/{len(df)} after UPX packing

![Packing Robustness](figures/packing_robustness.png)

## Discussion & Mitigations

Packing benign binaries with UPX raises entropy and introduces non-standard section names (`UPX0`/`UPX1`), shifting static ML scores upward. In operational triage, high `packer_suspicion_score` should trigger safe static unpacking (`upx -d`) or isolated sandbox inspection rather than automatic blocking.
"""
    report_md.write_text(summary_md, encoding="utf-8")
    print(f"[OK] Analyzed {len(df)} original vs. UPX-packed benign PEs. Results written to {csv_out} and {report_md}.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="TriageLens UPX Packing Robustness Experiment (benign PEs only)")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path(r"C:\Windows\System32"),
        help="Folder containing benign Windows .exe files (read-only; copies are made in temp dir).",
    )
    parser.add_argument("--limit", type=int, default=25, help="Maximum number of benign PE files to pack.")
    args = parser.parse_args()
    return run_experiment(args.source_dir, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
