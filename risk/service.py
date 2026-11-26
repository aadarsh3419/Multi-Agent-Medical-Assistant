import logging
from typing import Dict, Optional

import numpy as np

from .adapters import adapt_cardio, adapt_ckd, adapt_diabetes, adapt_stroke
from .registry import REGISTRY
from .schema import PatientFeatures


LOGGER = logging.getLogger(__name__)


def _probability(model, frame):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)
        if getattr(probabilities, "shape", ())[1] >= 2:
            return float(probabilities[0][1])
    prediction = model.predict(frame)
    return float(prediction[0])


def risk_band(probability: float) -> str:
    if probability < 0.33:
        return "low"
    if probability < 0.66:
        return "medium"
    return "high"


class RiskService:
    def __init__(self, registry=REGISTRY):
        self.registry = registry

    def run(self, features: PatientFeatures) -> Dict:
        results = {}
        ran = []
        skipped = []
        missing_fields = []

        adapters = {
            "diabetes": adapt_diabetes,
            "stroke": adapt_stroke,
            "ckd": adapt_ckd,
            "cardio": adapt_cardio,
        }
        for disease, adapter in adapters.items():
            model = self.registry.get(disease)
            if model is None:
                reason = self.registry.errors.get(disease, "model unavailable")
                skipped.append({"disease": disease, "reason": f"model disabled: {reason}"})
                continue
            frame, details, _assumed = adapter(features)
            required_missing = details["required_missing"]
            if required_missing:
                skipped.append({
                    "disease": disease,
                    "reason": "missing required fields",
                    "missing": required_missing,
                })
                missing_fields.extend(required_missing)
                continue
            try:
                probability = _probability(model, frame)
                results[disease] = {
                    "probability": probability,
                    "risk_band": risk_band(probability),
                    "imputed_by_model": details["imputed_by_model"],
                    "assumed_defaults": details["assumed_defaults"],
                }
                ran.append(disease)
            except Exception as exc:
                skipped.append({
                    "disease": disease,
                    "reason": f"prediction failed: {type(exc).__name__}: {exc}",
                })
                LOGGER.exception("Prediction failed for %s", disease)

        return {
            "models_ran": ran,
            "models_skipped": skipped,
            "missing_fields": sorted(set(missing_fields)),
            "results": results,
            "warnings": self._warnings(features),
        }

    def _warnings(self, features: PatientFeatures):
        warnings = []
        if features.gender == "male":
            warnings.append(
                "The diabetes model was trained only on female Pima Indian patients; "
                "a male user's diabetes result is less reliable."
            )
        return warnings
