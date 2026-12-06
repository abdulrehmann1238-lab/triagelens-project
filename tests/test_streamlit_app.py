"""Unit and smoke tests for Phase 8: Streamlit dashboard helpers and offline chart builders."""

from __future__ import annotations

from pathlib import Path

from triagelens.app.streamlit_app import (
    VERDICT_COLORS,
    _build_probability_gauge,
    _build_section_entropy_chart,
    _build_shap_bar_chart,
)
from triagelens.triage.scorer import analyze_pe_file
from tests.test_features import build_minimal_synthetic_pe


def test_streamlit_chart_builders_render_offline_plotly_figures(tmp_path: Path) -> None:
    pe_path = tmp_path / "ui_fixture.exe"
    pe_path.write_bytes(build_minimal_synthetic_pe())
    res = analyze_pe_file(pe_path)

    gauge = _build_probability_gauge(res.ml_probability, res.thresholds_used)
    assert len(gauge.data) == 1

    shap_fig = _build_shap_bar_chart(res)
    assert len(shap_fig.data) == 1
    assert len(shap_fig.data[0].y) == 8

    sec_fig = _build_section_entropy_chart(res.facts["sections"])
    assert len(sec_fig.data) == 1
    assert set(VERDICT_COLORS.keys()) == {"Malicious", "Suspicious", "Likely Benign", "Inconclusive"}
