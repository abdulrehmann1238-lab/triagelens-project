"""Tests for Phase 5: SHAP global/local explainability and graceful fallback."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from triagelens.config import load_config
from triagelens.features.pe_features import extract_pe_features
from triagelens.models.explain import explain_prediction, generate_global_shap_plots
from triagelens.models.predict import ModelPredictor
from tests.test_features import build_minimal_synthetic_pe


def test_local_shap_explanation_returns_top_8_with_plain_english(tmp_path: Path) -> None:
    cfg = load_config()
    predictor = ModelPredictor.from_config(cfg)

    pe_path = tmp_path / "benign_sample.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())
    extraction = extract_pe_features(pe_path)
    pred = predictor.predict_from_features(extraction.features)

    exp = explain_prediction(
        raw_model=predictor.raw_best_model,
        aligned_df=pred.aligned_df,
        top_k=8,
        background_sample=predictor.background_sample,
    )

    assert exp.method == "shap_tree"
    assert len(exp.top_features) == 8
    assert "model reasoning" in exp.note.lower()
    for item in exp.top_features:
        assert item.direction in ("toward_malicious", "toward_benign")
        assert len(item.plain_english) > 20
        assert np.isfinite(item.shap_value)


def test_fallback_explanation_when_non_tree_model_is_passed() -> None:
    class DummyNonTreeModel:
        feature_importances_ = np.array([0.5, 0.3, 0.2])

    df = pd.DataFrame([{"E_file": 7.5, "fileinfo": 0.0, "NumberOfSections": 4.0}])
    bg = pd.DataFrame(
        [
            {"E_file": 5.5, "fileinfo": 1.0, "NumberOfSections": 5.0},
            {"E_file": 6.0, "fileinfo": 1.0, "NumberOfSections": 4.0},
        ]
    )

    exp = explain_prediction(
        raw_model=DummyNonTreeModel(),
        aligned_df=df,
        top_k=3,
        background_sample=bg,
    )
    assert exp.method == "fallback_importance"
    assert len(exp.top_features) == 3
    assert len(exp.warnings) >= 1


def test_global_shap_plots_generated(tmp_path: Path) -> None:
    cfg = load_config()
    predictor = ModelPredictor.from_config(cfg)
    assert predictor.background_sample is not None

    summary_p, bar_p = generate_global_shap_plots(
        raw_model=predictor.raw_best_model,
        X_sample=predictor.background_sample,
        feature_names=predictor.schema.selected_features,
        figures_dir=tmp_path,
        max_rows=50,
    )
    assert summary_p is not None and summary_p.exists() and summary_p.stat().st_size > 1000
    assert bar_p is not None and bar_p.exists() and bar_p.stat().st_size > 1000
