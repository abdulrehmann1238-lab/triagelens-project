"""Typer command-line interface for TriageLens."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from triagelens import __version__
from triagelens.config import configure_logging, load_config
from triagelens.safety import SAFETY_DISCLAIMER

app = typer.Typer(
    name="triagelens",
    help="TriageLens — Explainable static malware triage pipeline for Windows PE files.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _check_yara_status() -> str:
    """Return a clean human-readable status string for optional YARA support."""
    try:
        import yara  # type: ignore  # noqa: F401

        return "Enabled (yara-python installed)"
    except ImportError:
        return "Disabled (yara-python not installed)"


@app.command()
def info(
    config: Optional[Path] = typer.Option(
        None, "--config", "-c", help="Optional path to config.yaml."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Display TriageLens version, model status, metrics summary, and YARA status."""
    configure_logging(verbose)
    cfg = load_config(config)

    table = Table(title=f"TriageLens v{__version__} — System Status", show_header=True)
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Status / Value", style="white")

    table.add_row("Safety Mode", SAFETY_DISCLAIMER)
    table.add_row("Max File Size", f"{cfg.safety.max_file_size_mb:.1f} MB")
    table.add_row("YARA Engine", _check_yara_status())
    table.add_row("Dataset Path", str(cfg.paths.raw_data))
    table.add_row("Dataset Exists", "Yes" if cfg.paths.raw_data.exists() else "No")

    model_path = cfg.paths.models_dir / "model.joblib"
    metrics_path = cfg.paths.models_dir / "metrics.json"
    schema_path = cfg.paths.models_dir / "feature_schema.json"

    table.add_row("Trained Model", str(model_path) if model_path.exists() else "Not trained yet")
    if schema_path.exists():
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            n_feats = len(schema.get("selected_features", []))
            table.add_row("Schema Features", str(n_feats))
        except Exception:
            table.add_row("Schema Features", "Unreadable schema file")

    if metrics_path.exists():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            best_name = metrics.get("best_model", "Unknown")
            test_m = metrics.get("test_metrics", {})
            roc_auc = test_m.get("roc_auc")
            f1 = test_m.get("f1")
            summary = f"{best_name}"
            if roc_auc is not None and f1 is not None:
                summary += f" (Test ROC-AUC={roc_auc:.4f}, F1={f1:.4f})"
            table.add_row("Best Model Metrics", summary)
        except Exception:
            table.add_row("Best Model Metrics", "Unreadable metrics file")
    else:
        table.add_row("Best Model Metrics", "Run `triagelens train` to train and evaluate")

    console.print(Panel(SAFETY_DISCLAIMER, style="bold yellow", expand=False))
    console.print(table)


@app.command()
def train(
    data: Optional[Path] = typer.Option(
        None, "--data", "-d", help="Path to tabular PE-feature CSV dataset."
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Train, calibrate, ablate, and evaluate TriageLens ML models."""
    configure_logging(verbose)
    cfg = load_config(config)
    console.print(Panel(SAFETY_DISCLAIMER, style="bold yellow", expand=False))

    try:
        from triagelens.models.train import run_training_pipeline

        report = run_training_pipeline(cfg, data_path=data)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Training failed:[/red] {exc}")
        raise typer.Exit(code=1)

    table = Table(title="Model Comparison (Held-Out Test Set)", show_header=True)
    table.add_column("Model", style="cyan")
    table.add_column("Acc", justify="right")
    table.add_column("Prec", justify="right")
    table.add_column("Rec", justify="right")
    table.add_column("F1", justify="right")
    table.add_column("ROC-AUC", justify="right")
    table.add_column("PR-AUC", justify="right")
    table.add_column("Train(s)", justify="right")

    for row in report["model_comparison"]:
        m = row["test_metrics"]
        table.add_row(
            row["model"],
            f"{m['accuracy']:.4f}",
            f"{m['precision']:.4f}",
            f"{m['recall']:.4f}",
            f"{m['f1']:.4f}",
            f"{m['roc_auc']:.4f}",
            f"{m['pr_auc']:.4f}",
            f"{row['train_time_sec']:.2f}",
        )
    console.print(table)

    best_m = report["best_calibrated_test_metrics"]
    console.print(
        f"[bold green]Best Calibrated Model:[/bold green] {report['best_model']} "
        f"(Test F1={best_m['f1']:.4f}, ROC-AUC={best_m['roc_auc']:.4f}, "
        f"Brier={best_m['brier_score']:.5f})"
    )
    if report.get("high_metric_warning"):
        console.print(f"[yellow]Leakage/Dataset Note:[/yellow] {report['high_metric_warning']}")
    console.print(
        f"Artifacts written to [cyan]{cfg.paths.models_dir}[/cyan] and [cyan]{cfg.paths.figures_dir}[/cyan]."
    )


@app.command()
def evaluate(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Regenerate evaluation figures, model card, and docs/EVALUATION.md from saved artifacts."""
    configure_logging(verbose)
    cfg = load_config(config)
    console.print(Panel(SAFETY_DISCLAIMER, style="bold yellow", expand=False))

    try:
        from triagelens.models.evaluate import regenerate_evaluation_artifacts

        report = regenerate_evaluation_artifacts(cfg)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Evaluation regeneration failed:[/red] {exc}")
        raise typer.Exit(code=1)

    best_m = report["best_calibrated_test_metrics"]
    console.print(
        f"[green]Regenerated evaluation artifacts for {report['best_model']}[/green] "
        f"(Test F1={best_m['f1']:.4f}, ROC-AUC={best_m['roc_auc']:.4f})."
    )


_VERDICT_STYLES: dict[str, str] = {
    "Malicious": "bold red",
    "Suspicious": "bold yellow",
    "Likely Benign": "bold green",
    "Inconclusive": "bold cyan",
}

_VERDICT_RISK_RANK: dict[str, int] = {
    "Malicious": 3,
    "Suspicious": 2,
    "Inconclusive": 1,
    "Likely Benign": 0,
}


def _looks_like_pe_candidate(path: Path) -> bool:
    """Quick binary check (reads only 2 bytes) to see if a file begins with DOS 'MZ' magic."""
    try:
        with path.open("rb") as handle:
            return handle.read(2) == b"MZ"
    except OSError:
        return False


@app.command()
def analyze(
    file: Path = typer.Argument(..., help="Path to the Windows PE file to analyze statically."),
    report: Optional[str] = typer.Option(
        None, "--report", "-r", help="Generate report format: html, json, or both."
    ),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Output directory for generated reports."
    ),
    mode: str = typer.Option(
        "default",
        "--mode",
        "-m",
        help="Operating threshold mode: default, high_recall, or low_false_positives.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Statically analyze a single PE file and print an explainable triage summary."""
    configure_logging(verbose)
    cfg = load_config(config)
    console.print(Panel(SAFETY_DISCLAIMER, style="bold yellow", expand=False))

    if not file.exists():
        console.print(f"[red]Error:[/red] File not found: {file}")
        raise typer.Exit(code=1)

    if report and report.lower() not in ("html", "json", "both"):
        console.print(f"[red]Error:[/red] Invalid --report format '{report}'. Use html, json, or both.")
        raise typer.Exit(code=1)

    try:
        from triagelens.report.builder import save_reports
        from triagelens.triage.scorer import analyze_pe_file

        result = analyze_pe_file(file, cfg=cfg, operating_mode=mode)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[red]Analysis failed:[/red] {exc}")
        raise typer.Exit(code=1)

    v_style = _VERDICT_STYLES.get(result.verdict, "white")
    prob_str = f"{result.ml_probability:.2%}" if result.ml_probability is not None else "N/A"
    summary_text = (
        f"Verdict: [{v_style}]{result.verdict}[/{v_style}]  "
        f"(Confidence: {result.confidence:.1%})\n"
        f"Calibrated ML Probability: [bold]{prob_str}[/bold]  |  "
        f"Packer Score: [bold]{result.packer_score:.2f}[/bold]  |  "
        f"YARA: {result.yara_status}\n"
        f"Rationale: {result.verdict_rationale}\n"
        f"SHA-256: {result.facts.get('sha256', 'N/A')}  |  "
        f"Time: {result.timings.get('total_ms', 0):.0f} ms"
    )
    console.print(Panel(summary_text, title=f"Triage Summary — {result.facts.get('filename', file.name)}"))

    if result.top_features:
        exp_table = Table(title="Top Feature Explanations (Model Reasoning)", show_header=True)
        exp_table.add_column("Feature", style="cyan", no_wrap=True)
        exp_table.add_column("SHAP", justify="right")
        exp_table.add_column("Explanation")
        for f in result.top_features:
            col = "red" if f.direction == "toward_malicious" else "green"
            exp_table.add_row(f.feature, f"[{col}]{f.shap_value:+.4f}[/{col}]", f.plain_english)
        console.print(exp_table)

    if result.yara_matches:
        y_table = Table(title="YARA Rule Matches", show_header=True)
        y_table.add_column("Rule", style="yellow")
        y_table.add_column("Severity")
        y_table.add_column("Description")
        for m in result.yara_matches:
            y_table.add_row(m.rule, m.severity, m.description)
        console.print(y_table)

    if result.warnings:
        console.print("[yellow]Warnings:[/yellow]")
        for w in result.warnings:
            console.print(f"  • {w}")

    if report:
        out_dir = out or cfg.paths.samples_report_dir
        written = save_reports(result, out_dir=out_dir, fmt=report)
        for kind, path in written.items():
            console.print(f"[green]Saved {kind.upper()} report:[/green] {path}")


@app.command()
def batch(
    folder: Path = typer.Argument(..., help="Folder containing PE files to analyze statically."),
    csv_out: Optional[Path] = typer.Option(None, "--csv", help="Output CSV path sorted by risk."),
    recursive: bool = typer.Option(False, "--recursive", help="Recurse into subdirectories."),
    mode: str = typer.Option(
        "default",
        "--mode",
        "-m",
        help="Operating threshold mode: default, high_recall, or low_false_positives.",
    ),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to config.yaml."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Enable debug logging."),
) -> None:
    """Statically analyze all PE files in a folder and output a risk-sorted CSV summary."""
    configure_logging(verbose)
    cfg = load_config(config)
    console.print(Panel(SAFETY_DISCLAIMER, style="bold yellow", expand=False))

    if not folder.exists() or not folder.is_dir():
        console.print(f"[red]Error:[/red] Folder not found or not a directory: {folder}")
        raise typer.Exit(code=1)

    iterator = folder.rglob("*") if recursive else folder.glob("*")
    all_files = sorted(p for p in iterator if p.is_file())
    pe_candidates = [p for p in all_files if _looks_like_pe_candidate(p)]
    skipped_non_pe = len(all_files) - len(pe_candidates)

    if not pe_candidates:
        console.print(
            f"[yellow]No PE files (starting with 'MZ') found in {folder} "
            f"(checked {len(all_files)} file(s)).[/yellow]"
        )
        raise typer.Exit(code=0)

    try:
        import pandas as pd

        from triagelens.models.predict import ModelPredictor
        from triagelens.rules.yara_engine import YaraEngine
        from triagelens.triage.scorer import analyze_pe_file

        predictor = ModelPredictor.from_config(cfg)
        yara_engine = YaraEngine(cfg.paths.rules_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(code=1)

    rows: list[dict[str, object]] = []
    for candidate in pe_candidates:
        res = analyze_pe_file(
            candidate,
            cfg=cfg,
            predictor=predictor,
            yara_engine=yara_engine,
            operating_mode=mode,
        )
        rows.append(
            {
                "filename": res.facts.get("filename", candidate.name),
                "path": str(candidate),
                "verdict": res.verdict,
                "risk_rank": _VERDICT_RISK_RANK.get(res.verdict, 0),
                "ml_probability": (
                    round(res.ml_probability, 4) if res.ml_probability is not None else -1.0
                ),
                "confidence": round(res.confidence, 4),
                "packer_score": round(res.packer_score, 4),
                "yara_hits": len(res.yara_matches),
                "sha256": res.facts.get("sha256", "N/A"),
                "warnings": len(res.warnings),
                "time_ms": res.timings.get("total_ms", 0.0),
            }
        )

    df = pd.DataFrame(rows).sort_values(
        by=["risk_rank", "ml_probability", "packer_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    df_export = df.drop(columns=["risk_rank"])

    table = Table(
        title=f"Batch Triage Results ({len(df_export)} PE files; {skipped_non_pe} non-PE skipped)",
        show_header=True,
    )
    table.add_column("Filename", style="cyan")
    table.add_column("Verdict")
    table.add_column("ML Prob", justify="right")
    table.add_column("Packer", justify="right")
    table.add_column("YARA", justify="right")
    table.add_column("Time(ms)", justify="right")

    for _, row in df_export.iterrows():
        v = str(row["verdict"])
        style = _VERDICT_STYLES.get(v, "white")
        prob_val = float(row["ml_probability"])
        prob_disp = f"{prob_val:.2%}" if prob_val >= 0 else "N/A"
        table.add_row(
            str(row["filename"]),
            f"[{style}]{v}[/{style}]",
            prob_disp,
            f"{float(row['packer_score']):.2f}",
            str(int(row["yara_hits"])),
            f"{float(row['time_ms']):.0f}",
        )
    console.print(table)

    if csv_out:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        df_export.to_csv(csv_out, index=False)
        console.print(f"[green]Saved risk-sorted CSV summary to:[/green] {csv_out}")


def main() -> None:
    """Console entry point for ``triagelens``."""
    app()


if __name__ == "__main__":
    main()
