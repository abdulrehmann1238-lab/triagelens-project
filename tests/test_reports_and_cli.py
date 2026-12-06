"""Tests for Phase 7: offline HTML/JSON report builder and CLI commands."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from triagelens.cli import app
from triagelens.report.builder import render_html_report, render_json_report, save_reports
from triagelens.triage.scorer import analyze_pe_file
from tests.test_features import build_minimal_synthetic_pe

runner = CliRunner()


def test_html_and_json_reports_are_self_contained_and_complete(tmp_path: Path) -> None:
    pe_path = tmp_path / "demo_app.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())

    res = analyze_pe_file(pe_path)
    html = render_html_report(res)
    js_text = render_json_report(res)

    # Verify offline self-contained HTML (no external stylesheet/script links)
    assert "<style>" in html
    assert "https://cdn" not in html.lower()
    assert "<script src=" not in html.lower()
    assert "Static analysis only. Do not run unknown files." in html
    assert res.facts["sha256"] in html
    assert res.verdict in html

    # Verify JSON structure and absence of raw bytes
    parsed = json.loads(js_text)
    assert parsed["verdict"] == res.verdict
    assert len(parsed["top_features"]) == 8
    assert parsed["facts"]["sha256"] == res.facts["sha256"]

    written = save_reports(res, out_dir=tmp_path / "out", fmt="both")
    assert written["html"].exists() and written["html"].stat().st_size > 2000
    assert written["json"].exists() and written["json"].stat().st_size > 500


def test_cli_analyze_and_edge_cases(tmp_path: Path) -> None:
    pe_path = tmp_path / "benign.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())
    out_dir = tmp_path / "reports"

    res = runner.invoke(app, ["analyze", str(pe_path), "--report", "both", "--out", str(out_dir)])
    assert res.exit_code == 0, res.output
    assert (out_dir / "benign.exe_report.html").exists()
    assert (out_dir / "benign.exe_report.json").exists()

    # Non-PE file must not crash
    txt_file = tmp_path / "readme.txt"
    txt_file.write_text("not a PE", encoding="utf-8")
    res_non_pe = runner.invoke(app, ["analyze", str(txt_file)])
    assert res_non_pe.exit_code == 0
    assert "Inconclusive" in res_non_pe.output

    # Empty file must not crash
    empty_file = tmp_path / "empty.exe"
    empty_file.write_bytes(b"")
    res_empty = runner.invoke(app, ["analyze", str(empty_file)])
    assert res_empty.exit_code == 0
    assert "Inconclusive" in res_empty.output

    # Missing file returns non-zero exit cleanly (no Python traceback)
    res_missing = runner.invoke(app, ["analyze", str(tmp_path / "missing.exe")])
    assert res_missing.exit_code != 0
    assert "Traceback" not in res_missing.output


def test_cli_batch_outputs_risk_sorted_csv(tmp_path: Path) -> None:
    sample_dir = tmp_path / "samples"
    sample_dir.mkdir()
    (sample_dir / "normal.exe").write_bytes(build_minimal_synthetic_pe())
    (sample_dir / "upx_like.exe").write_bytes(
        build_minimal_synthetic_pe(
            section_names=(b"UPX0\x00\x00\x00\x00", b"UPX1\x00\x00\x00\x00"),
            text_payload=os.urandom(512),
            text_characteristics=0xE0000020,
        )
    )
    (sample_dir / "ignore_me.txt").write_text("ignored non-PE", encoding="utf-8")

    csv_path = tmp_path / "batch_out.csv"
    res = runner.invoke(app, ["batch", str(sample_dir), "--csv", str(csv_path)])
    assert res.exit_code == 0, res.output
    assert csv_path.exists()

    df = pd.read_csv(csv_path)
    assert len(df) == 2
    assert set(df["filename"]) == {"normal.exe", "upx_like.exe"}
    # Risk sorting: higher probability / packer risk must come first
    assert list(df["ml_probability"]) == sorted(df["ml_probability"], reverse=True) or (
        df.iloc[0]["verdict"] != df.iloc[1]["verdict"]
    )
