"""Model loading and inference wrapper with strict schema alignment."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from triagelens.config import AppConfig, load_config
from triagelens.features.schema import FeatureSchema, align_features_to_schema

logger = logging.getLogger(__name__)


@dataclass
class PredictionOutput:
    """Calibrated ML probability output and aligned feature DataFrame."""

    probability: float
    raw_probability: float
    model_name: str
    operating_thresholds: dict[str, dict[str, Any]]
    aligned_df: pd.DataFrame
    alignment_warnings: list[str] = field(default_factory=list)
    inference_time_ms: float = 0.0


class ModelPredictor:
    """Loads ``models/model.joblib`` and ``models/feature_schema.json`` for safe inference."""

    def __init__(
        self,
        model_path: Path | str,
        schema_path: Path | str,
    ) -> None:
        self.model_path = Path(model_path)
        self.schema_path = Path(schema_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Run `triagelens train` first."
            )
        if not self.schema_path.exists():
            raise FileNotFoundError(
                f"Feature schema not found at {self.schema_path}. Run `triagelens train` first."
            )

        self.bundle: dict[str, Any] = joblib.load(self.model_path)
        self.schema: FeatureSchema = FeatureSchema.load(self.schema_path)
        self.calibrated_model = self.bundle["calibrated_model"]
        self.raw_best_model = self.bundle["raw_best_model"]
        self.model_name: str = str(self.bundle.get("best_model_name", "Unknown"))
        self.operating_thresholds: dict[str, dict[str, Any]] = dict(
            self.bundle.get("operating_thresholds", {})
        )
        self.background_sample: pd.DataFrame | None = self.bundle.get("background_sample")

    @classmethod
    def from_config(cls, cfg: AppConfig | None = None) -> "ModelPredictor":
        resolved = cfg or load_config()
        return cls(
            model_path=resolved.paths.models_dir / "model.joblib",
            schema_path=resolved.paths.models_dir / "feature_schema.json",
        )

    def predict_from_features(self, extracted_features: dict[str, float]) -> PredictionOutput:
        """Align extracted PE features to the trained schema and predict malice probability."""
        t0 = time.perf_counter()
        aligned_df, warnings = align_features_to_schema(extracted_features, self.schema)
        cal_prob = float(self.calibrated_model.predict_proba(aligned_df)[0, 1])
        raw_prob = float(self.raw_best_model.predict_proba(aligned_df)[0, 1])
        # Clamp strictly to [0.0, 1.0] for numerical cleanliness
        cal_prob = max(0.0, min(1.0, cal_prob))
        raw_prob = max(0.0, min(1.0, raw_prob))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return PredictionOutput(
            probability=cal_prob,
            raw_probability=raw_prob,
            model_name=self.model_name,
            operating_thresholds=self.operating_thresholds,
            aligned_df=aligned_df,
            alignment_warnings=warnings,
            inference_time_ms=round(elapsed_ms, 2),
        )
