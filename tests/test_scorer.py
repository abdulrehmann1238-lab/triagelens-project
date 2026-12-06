"""Tests for Phase 6: YARA fallback/engine and triage verdict scorer edge cases."""

from __future__ import annotations

from pathlib import Path

from triagelens.config import TriageConfig, load_config
from triagelens.rules.yara_engine import YaraEngine, YaraMatch
from triagelens.triage.scorer import analyze_pe_file, compute_triage_verdict
from tests.test_features import build_minimal_synthetic_pe


def test_parse_failure_forces_inconclusive() -> None:
    verdict, conf, rationale, _ = compute_triage_verdict(
        ml_probability=0.95,
        yara_matches=[],
        packer_score=0.0,
        parse_warnings=[],
        is_valid_pe=False,
        invalid_reason="Missing MZ header",
    )
    assert verdict == "Inconclusive"
    assert conf == 0.0
    assert "missing mz" in rationale.lower()


def test_excessive_parse_warnings_forces_inconclusive() -> None:
    cfg = TriageConfig(max_parse_warnings_for_conclusive=3)
    verdict, _, rationale, _ = compute_triage_verdict(
        ml_probability=0.85,
        yara_matches=[],
        packer_score=0.0,
        parse_warnings=["w1", "w2", "w3"],
        is_valid_pe=True,
        triage_cfg=cfg,
    )
    assert verdict == "Inconclusive"
    assert "warnings" in rationale.lower()


def test_high_probability_returns_malicious() -> None:
    verdict, conf, _, _ = compute_triage_verdict(
        ml_probability=0.88,
        yara_matches=[],
        packer_score=0.1,
        parse_warnings=[],
    )
    assert verdict == "Malicious"
    assert conf >= 0.85


def test_mid_probability_plus_high_severity_yara_returns_malicious() -> None:
    hit = YaraMatch(
        rule="TriageLens_Process_Injection_API_Cluster",
        severity="high",
        description="Injection API triplet",
    )
    verdict, conf, rationale, _ = compute_triage_verdict(
        ml_probability=0.45,
        yara_matches=[hit],
        packer_score=0.0,
        parse_warnings=[],
    )
    assert verdict == "Malicious"
    assert conf >= 0.70
    assert "TriageLens_Process_Injection_API_Cluster" in rationale


def test_mid_probability_without_yara_returns_suspicious() -> None:
    verdict, _, _, _ = compute_triage_verdict(
        ml_probability=0.52,
        yara_matches=[],
        packer_score=0.1,
        parse_warnings=[],
    )
    assert verdict == "Suspicious"


def test_high_packer_suspicion_with_yara_hit_returns_suspicious() -> None:
    hit = YaraMatch(
        rule="TriageLens_UPX_Section_Names",
        severity="medium",
        description="UPX sections",
    )
    verdict, _, rationale, _ = compute_triage_verdict(
        ml_probability=0.15,
        yara_matches=[hit],
        packer_score=0.65,
        parse_warnings=[],
    )
    assert verdict == "Suspicious"
    assert "packer" in rationale.lower()


def test_low_probability_no_yara_returns_likely_benign() -> None:
    verdict, conf, _, _ = compute_triage_verdict(
        ml_probability=0.08,
        yara_matches=[],
        packer_score=0.0,
        parse_warnings=[],
    )
    assert verdict == "Likely Benign"
    assert conf >= 0.90


def test_operating_modes_adjust_thresholds() -> None:
    op = {
        "high_recall": {"threshold": 0.25},
        "low_false_positives": {"threshold": 0.85},
    }
    v_hr, _, _, th_hr = compute_triage_verdict(
        ml_probability=0.30,
        yara_matches=[],
        packer_score=0.0,
        parse_warnings=[],
        operating_mode="high_recall",
        operating_thresholds=op,
    )
    v_lf, _, _, th_lf = compute_triage_verdict(
        ml_probability=0.30,
        yara_matches=[],
        packer_score=0.0,
        parse_warnings=[],
        operating_mode="low_false_positives",
        operating_thresholds=op,
    )
    assert th_hr["t_high"] == 0.25
    assert th_lf["t_high"] == 0.85
    assert v_hr == "Malicious"
    assert v_lf == "Likely Benign"


def test_yara_engine_graceful_behavior_and_end_to_end_triage(tmp_path: Path) -> None:
    cfg = load_config()
    engine = YaraEngine(cfg.paths.rules_dir)
    scan_res = engine.scan_bytes(b"MZ" + b"UPX0" + b"UPX1")
    # Whether yara-python is installed or not, scan_bytes must never crash
    assert isinstance(scan_res.status_message, str)
    assert isinstance(scan_res.matches, list)

    # Full end-to-end triage on a synthetic valid PE
    pe_path = tmp_path / "fixture.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())
    res = analyze_pe_file(pe_path, cfg=cfg, yara_engine=engine)
    assert res.verdict in ("Malicious", "Suspicious", "Likely Benign", "Inconclusive")
    assert res.ml_probability is not None and 0.0 <= res.ml_probability <= 1.0
    assert len(res.top_features) == 8
    assert res.timings["total_ms"] > 0

    # End-to-end triage on a non-PE file -> Inconclusive without crashing
    txt_path = tmp_path / "not_a_pe.txt"
    txt_path.write_text("plain text", encoding="utf-8")
    bad_res = analyze_pe_file(txt_path, cfg=cfg, yara_engine=engine)
    assert bad_res.verdict == "Inconclusive"
    assert bad_res.ml_probability is None
