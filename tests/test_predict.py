"""Tests for Phase 4: saved model prediction and schema alignment."""

from __future__ import annotations

from pathlib import Path

from triagelens.config import load_config
from triagelens.features.pe_features import extract_pe_features
from triagelens.models.predict import ModelPredictor
from tests.test_features import build_minimal_synthetic_pe


def test_predict_loads_saved_model_and_predicts_on_synthetic_pe(tmp_path: Path) -> None:
    cfg = load_config()
    predictor = ModelPredictor.from_config(cfg)

    pe_path = tmp_path / "benign_fixture.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())
    extraction = extract_pe_features(pe_path)

    pred = predictor.predict_from_features(extraction.features)
    assert 0.0 <= pred.probability <= 1.0
    assert 0.0 <= pred.raw_probability <= 1.0
    assert pred.alignment_warnings == []
    assert list(pred.aligned_df.columns) == predictor.schema.selected_features
    assert "high_recall" in pred.operating_thresholds
    assert "low_false_positives" in pred.operating_thresholds


def test_predict_handles_missing_features_gracefully() -> None:
    cfg = load_config()
    predictor = ModelPredictor.from_config(cfg)

    # Deliberately pass only 2 features to verify missing -> 0.0 + warning behavior
    partial_features = {"NumberOfSections": 4.0, "E_file": 5.5}
    pred = predictor.predict_from_features(partial_features)

    assert 0.0 <= pred.probability <= 1.0
    assert len(pred.alignment_warnings) == len(predictor.schema.selected_features) - 2
