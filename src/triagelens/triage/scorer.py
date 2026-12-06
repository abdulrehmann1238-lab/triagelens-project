"""Transparent triage scorer and end-to-end static PE analysis orchestrator.

Combines calibrated ML probability, optional YARA rule matches, heuristic
``packer_suspicion_score``, and PE structural parse quality into an explainable
verdict: ``Malicious``, ``Suspicious``, ``Likely Benign``, or ``Inconclusive``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from triagelens import __version__
from triagelens.config import AppConfig, TriageConfig, load_config
from triagelens.features.pe_features import extract_pe_features
from triagelens.models.explain import (
    MODEL_REASONING_NOTE,
    FeatureExplanation,
    explain_prediction,
)
from triagelens.models.predict import ModelPredictor
from triagelens.rules.yara_engine import YaraEngine, YaraMatch, YaraScanResult
from triagelens.safety import SAFETY_DISCLAIMER, sanitize_filename, validate_pe_file

logger = logging.getLogger(__name__)


@dataclass
class TriageResult:
    """Complete static triage verdict and evidence bundle for one file."""

    verdict: str  # "Malicious" | "Suspicious" | "Likely Benign" | "Inconclusive"
    confidence: float
    ml_probability: float | None
    raw_ml_probability: float | None
    model_name: str
    operating_mode: str
    thresholds_used: dict[str, float]
    verdict_rationale: str
    yara_available: bool
    yara_status: str
    yara_matches: list[YaraMatch] = field(default_factory=list)
    top_features: list[FeatureExplanation] = field(default_factory=list)
    explanation_method: str = ""
    explanation_note: str = MODEL_REASONING_NOTE
    packer_score: float = 0.0
    packer_reasons: list[str] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    disclaimer: str = SAFETY_DISCLAIMER
    tool_version: str = __version__
    analyzed_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-safe dictionary (never includes raw binary bytes)."""
        return {
            "verdict": self.verdict,
            "confidence": round(float(self.confidence), 4),
            "ml_probability": (
                round(float(self.ml_probability), 4) if self.ml_probability is not None else None
            ),
            "raw_ml_probability": (
                round(float(self.raw_ml_probability), 4)
                if self.raw_ml_probability is not None
                else None
            ),
            "model_name": self.model_name,
            "operating_mode": self.operating_mode,
            "thresholds_used": self.thresholds_used,
            "verdict_rationale": self.verdict_rationale,
            "yara_available": self.yara_available,
            "yara_status": self.yara_status,
            "yara_matches": [asdict(m) for m in self.yara_matches],
            "top_features": [asdict(f) for f in self.top_features],
            "explanation_method": self.explanation_method,
            "explanation_note": self.explanation_note,
            "packer_score": round(float(self.packer_score), 4),
            "packer_reasons": list(self.packer_reasons),
            "facts": self.facts,
            "warnings": list(self.warnings),
            "timings": self.timings,
            "disclaimer": self.disclaimer,
            "tool_version": self.tool_version,
            "analyzed_at": self.analyzed_at,
        }


def resolve_thresholds(
    triage_cfg: TriageConfig,
    operating_mode: str = "default",
    operating_thresholds: dict[str, dict[str, Any]] | None = None,
) -> tuple[float, float]:
    """Resolve ``(t_mid, t_high)`` thresholds for the selected operating mode.

    Supported modes:
    - ``default``: config defaults (``threshold_mid``, ``threshold_high``).
    - ``high_recall``: lowers ``t_high`` to validation-tuned high-recall threshold.
    - ``low_false_positives``: raises ``t_high`` to validation-tuned low-FPR threshold.
    """
    t_mid = float(triage_cfg.threshold_mid)
    t_high = float(triage_cfg.threshold_high)
    op = operating_thresholds or {}

    mode = operating_mode.lower().strip()
    if mode == "high_recall" and "high_recall" in op:
        t_high = float(op["high_recall"]["threshold"])
        t_mid = min(t_mid, max(0.10, round(t_high * 0.65, 4)))
    elif mode == "low_false_positives" and "low_false_positives" in op:
        t_high = float(op["low_false_positives"]["threshold"])
        t_mid = max(t_mid, min(t_high - 0.10, 0.50))

    if t_mid >= t_high:
        t_mid = max(0.05, round(t_high - 0.10, 4))
    return round(t_mid, 4), round(t_high, 4)


def compute_triage_verdict(
    ml_probability: float | None,
    yara_matches: list[YaraMatch],
    packer_score: float,
    parse_warnings: list[str],
    is_valid_pe: bool = True,
    invalid_reason: str = "",
    triage_cfg: TriageConfig | None = None,
    operating_mode: str = "default",
    operating_thresholds: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, float, str, dict[str, float]]:
    """Apply TriageLens's transparent rule table to produce ``(verdict, confidence, rationale, thresholds)``.

    Rule table:
    1. Parse failure (invalid PE, missing probability, or >= ``max_parse_warnings_for_conclusive``)
       -> **Inconclusive**.
    2. ``p >= t_high`` OR (``p >= t_mid`` AND high-severity YARA hit)
       -> **Malicious**.
    3. ``t_mid <= p < t_high`` OR (high packer suspicion with any YARA hit)
       OR (high-severity YARA hit alone) OR (very high packer suspicion >= 0.75 with ``p >= 0.25``)
       -> **Suspicious**.
    4. Otherwise -> **Likely Benign**.
    """
    cfg = triage_cfg or TriageConfig()
    t_mid, t_high = resolve_thresholds(cfg, operating_mode, operating_thresholds)
    thresholds_used = {
        "t_mid": t_mid,
        "t_high": t_high,
        "packer_high": float(cfg.packer_suspicion_high),
    }

    # Rule 1: Invalid PE or severe parse failure -> Inconclusive
    if not is_valid_pe:
        reason = invalid_reason or "File did not pass static PE validation."
        return "Inconclusive", 0.0, f"Inconclusive: {reason}", thresholds_used

    if ml_probability is None:
        return (
            "Inconclusive",
            0.0,
            "Inconclusive: ML model probability could not be computed.",
            thresholds_used,
        )

    if len(parse_warnings) >= cfg.max_parse_warnings_for_conclusive:
        return (
            "Inconclusive",
            0.25,
            (
                f"Inconclusive: PE parsing produced {len(parse_warnings)} structural warnings "
                f"(limit {cfg.max_parse_warnings_for_conclusive}), so static features may be incomplete."
            ),
            thresholds_used,
        )

    p = max(0.0, min(1.0, float(ml_probability)))
    high_yara = [m for m in yara_matches if m.severity in ("high", "critical")]
    any_yara = len(yara_matches) > 0
    packer_high = packer_score >= cfg.packer_suspicion_high

    # Rule 2: Malicious
    if p >= t_high:
        conf = round(min(0.99, p + (0.05 if high_yara else 0.0)), 4)
        extra = f" corroborated by {len(high_yara)} high-severity YARA match(es)" if high_yara else ""
        rationale = (
            f"Calibrated ML probability ({p:.2%}) meets or exceeds the high-risk threshold "
            f"({t_high:.2%}){extra}."
        )
        return "Malicious", conf, rationale, thresholds_used

    if p >= t_mid and len(high_yara) >= 1:
        conf = round(min(0.95, max(p, 0.75)), 4)
        rule_names = ", ".join(m.rule for m in high_yara[:3])
        rationale = (
            f"Moderate ML probability ({p:.2%} >= {t_mid:.2%}) combined with high-severity "
            f"YARA match(es): {rule_names}."
        )
        return "Malicious", conf, rationale, thresholds_used

    # Rule 3: Suspicious
    if t_mid <= p < t_high:
        conf = round(0.5 + 0.3 * ((p - t_mid) / max(1e-6, t_high - t_mid)), 4)
        rationale = (
            f"Calibrated ML probability ({p:.2%}) falls in the review band "
            f"[{t_mid:.2%}, {t_high:.2%}). Manual analyst inspection recommended."
        )
        return "Suspicious", conf, rationale, thresholds_used

    if packer_high and any_yara:
        conf = round(min(0.85, max(0.55, packer_score)), 4)
        rationale = (
            f"High packer suspicion score ({packer_score:.2f} >= {cfg.packer_suspicion_high:.2f}) "
            f"combined with {len(yara_matches)} YARA indicator match(es)."
        )
        return "Suspicious", conf, rationale, thresholds_used

    if len(high_yara) >= 1:
        conf = 0.65
        rule_names = ", ".join(m.rule for m in high_yara[:3])
        rationale = (
            f"ML probability is low ({p:.2%}), but high-severity YARA rule(s) matched ({rule_names}). "
            "Flagged as Suspicious for analyst review."
        )
        return "Suspicious", conf, rationale, thresholds_used

    if packer_score >= 0.75 and p >= 0.25:
        conf = 0.55
        rationale = (
            f"Strong packing indicators (score {packer_score:.2f}) paired with non-trivial ML score ({p:.2%})."
        )
        return "Suspicious", conf, rationale, thresholds_used

    # Rule 4: Likely Benign
    conf = round(max(0.50, 1.0 - p), 4)
    note = (
        f" Note: elevated packer suspicion ({packer_score:.2f}) observed; legitimately packed software can appear high-entropy."
        if packer_high
        else ""
    )
    rationale = (
        f"Calibrated ML probability ({p:.2%}) is below the review threshold ({t_mid:.2%}) "
        f"with no high-severity YARA hits.{note}"
    )
    return "Likely Benign", conf, rationale, thresholds_used


def analyze_pe_file(
    file_path: Path | str,
    cfg: AppConfig | None = None,
    predictor: ModelPredictor | None = None,
    yara_engine: YaraEngine | None = None,
    operating_mode: str = "default",
    display_name: str | None = None,
) -> TriageResult:
    """Run the full static TriageLens pipeline on a single file safely.

    Steps:
        1. Safety validation (size limit, MZ/PE magic, never-execute check).
        2. Static PE feature extraction (ClaMP features + imports, strings, packer score).
        3. Calibrated ML inference with schema alignment.
        4. Local SHAP explanation (top-8 features in plain English).
        5. Optional YARA rule scan (graceful fallback if unavailable).
        6. Transparent triage verdict scoring.
    """
    t_total = time.perf_counter()
    resolved_cfg = cfg or load_config()
    path = Path(file_path)
    safe_name = sanitize_filename(display_name or path.name)

    engine = yara_engine or YaraEngine(resolved_cfg.paths.rules_dir)

    # 1. Safety pre-flight
    t0 = time.perf_counter()
    safety = validate_pe_file(path, max_size_bytes=resolved_cfg.safety.max_file_size_bytes)
    safety_ms = (time.perf_counter() - t0) * 1000.0

    if not safety.is_valid_pe:
        verdict, conf, rationale, thresholds_used = compute_triage_verdict(
            ml_probability=None,
            yara_matches=[],
            packer_score=0.0,
            parse_warnings=[],
            is_valid_pe=False,
            invalid_reason=safety.reason,
            triage_cfg=resolved_cfg.triage,
            operating_mode=operating_mode,
        )
        return TriageResult(
            verdict=verdict,
            confidence=conf,
            ml_probability=None,
            raw_ml_probability=None,
            model_name="N/A",
            operating_mode=operating_mode,
            thresholds_used=thresholds_used,
            verdict_rationale=rationale,
            yara_available=engine.scan_bytes(b"").available,
            yara_status=(
                "YARA skipped (invalid PE)" if engine.scan_bytes(b"").available else "YARA disabled (not installed)"
            ),
            facts={
                "filename": safe_name,
                "file_size_bytes": safety.file_size,
                "sha256": "N/A",
                "md5": "N/A",
            },
            warnings=[safety.reason],
            timings={
                "safety_ms": round(safety_ms, 2),
                "total_ms": round((time.perf_counter() - t_total) * 1000.0, 2),
            },
        )

    # 2. Static PE extraction
    extraction = extract_pe_features(
        path,
        max_file_size_bytes=resolved_cfg.safety.max_file_size_bytes,
        max_string_scan_bytes=resolved_cfg.safety.max_string_scan_bytes,
        display_name=safe_name,
    )

    # 3. ML prediction
    mdl = predictor or ModelPredictor.from_config(resolved_cfg)
    prediction = mdl.predict_from_features(extraction.features)

    # 4. Local SHAP explanation
    t_exp = time.perf_counter()
    explanation = explain_prediction(
        raw_model=mdl.raw_best_model,
        aligned_df=prediction.aligned_df,
        top_k=resolved_cfg.explainability.top_k_features,
        background_sample=mdl.background_sample,
    )
    explain_ms = (time.perf_counter() - t_exp) * 1000.0

    # 5. Optional YARA scan
    yara_res: YaraScanResult = engine.scan_file(
        path, max_size_bytes=resolved_cfg.safety.max_file_size_bytes
    )

    # 6. Combine signals into final triage verdict
    all_warnings = (
        list(safety.warnings)
        + list(extraction.parse_warnings)
        + list(prediction.alignment_warnings)
        + list(explanation.warnings)
        + list(yara_res.warnings)
    )

    verdict, conf, rationale, thresholds_used = compute_triage_verdict(
        ml_probability=prediction.probability,
        yara_matches=yara_res.matches,
        packer_score=extraction.packer_suspicion_score,
        parse_warnings=extraction.parse_warnings,
        is_valid_pe=True,
        triage_cfg=resolved_cfg.triage,
        operating_mode=operating_mode,
        operating_thresholds=prediction.operating_thresholds,
    )

    total_ms = (time.perf_counter() - t_total) * 1000.0
    return TriageResult(
        verdict=verdict,
        confidence=conf,
        ml_probability=prediction.probability,
        raw_ml_probability=prediction.raw_probability,
        model_name=prediction.model_name,
        operating_mode=operating_mode,
        thresholds_used=thresholds_used,
        verdict_rationale=rationale,
        yara_available=yara_res.available,
        yara_status=yara_res.status_message,
        yara_matches=yara_res.matches,
        top_features=explanation.top_features,
        explanation_method=explanation.method,
        explanation_note=explanation.note,
        packer_score=extraction.packer_suspicion_score,
        packer_reasons=extraction.packer_reasons,
        facts=extraction.facts,
        warnings=all_warnings,
        timings={
            "safety_ms": round(safety_ms, 2),
            "extract_ms": extraction.extraction_time_ms,
            "predict_ms": prediction.inference_time_ms,
            "explain_ms": round(explain_ms, 2),
            "yara_ms": yara_res.scan_time_ms,
            "total_ms": round(total_ms, 2),
        },
    )
