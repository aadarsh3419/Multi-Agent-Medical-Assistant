from typing import Dict, Iterable

from .registry import REGISTRY
from .schema import PatientFeatures
from .adapters import adapt_cardio, adapt_ckd, adapt_diabetes, adapt_stroke
from .service import _probability, risk_band
from config import make_llm


ADAPTERS = {
    "diabetes": adapt_diabetes,
    "stroke": adapt_stroke,
    "ckd": adapt_ckd,
    "cardio": adapt_cardio,
}


def what_if(features: PatientFeatures, runnable: Iterable[str], registry=REGISTRY) -> Dict[str, Dict]:
    results = {}
    if features.model_dump(exclude_none=True) == {}:
        return results
    for disease in runnable:
        model = registry.get(disease)
        if model is None:
            continue
        baseline_frame, baseline_details, _ = ADAPTERS[disease](features)
        if baseline_details["required_missing"]:
            continue
        base = _probability(model, baseline_frame)
        changes = {}
        for field_name, value in features.model_dump(exclude_none=True).items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0:
                continue
            field_results = {}
            for percent in (10, 20):
                changed = features.model_copy(deep=True)
                setattr(changed, field_name, value * (1 + percent / 100.0))
                frame, details, _ = ADAPTERS[disease](changed)
                if details["required_missing"]:
                    continue
                probability = _probability(model, frame)
                field_results[f"+{percent}%"] = {
                    "probability": probability,
                    "probability_change": probability - base,
                    "risk_band": risk_band(probability),
                }
            if field_results:
                changes[field_name] = field_results
        results[disease] = {"baseline_probability": base, "changes": changes}
    return results


def simple_explanation(payload: Dict) -> str:
    lines = ["This is a screening estimate, not a medical diagnosis."]
    for disease, result in payload.get("results", {}).items():
        probability = result["probability"] * 100
        lines.append(
            f"{disease.capitalize()}: {probability:.1f}% model estimate ({result['risk_band']} band)."
        )
    if payload.get("models_skipped"):
        lines.append("Skipped models: " + ", ".join(
            f"{item['disease']} ({item['reason']})" for item in payload["models_skipped"]
        ))
    if payload.get("missing_fields"):
        lines.append("Please provide missing values: " + ", ".join(payload["missing_fields"]) + ".")
    return "\n".join(lines)


def explain_with_gemini(payload: Dict) -> str:
    prompt = (
        "Explain these risk screening results in simple, calm language for a patient. "
        "Do not diagnose, do not invent numbers, and clearly say that clinical follow-up is needed. "
        "Mention skipped models and missing values clearly.\n"
        f"Structured result: {payload}"
    )
    try:
        response = make_llm(0.3).invoke(prompt)
        return getattr(response, "content", str(response))
    except Exception:
        return simple_explanation(payload)


def shap_explanation(features: PatientFeatures, disease: str, registry=REGISTRY, enabled: bool = False) -> Dict:
    if not enabled:
        return {"enabled": False, "values": None}
    try:
        import shap
    except ImportError:
        return {"enabled": False, "values": None, "reason": "shap is not installed"}
    model = registry.get(disease)
    if model is None:
        return {"enabled": False, "values": None, "reason": "model unavailable"}
    frame, details, _ = ADAPTERS[disease](features)
    if details["required_missing"]:
        return {"enabled": False, "values": None, "reason": "required fields missing"}
    try:
        explainer = shap.TreeExplainer(model)
        values = explainer.shap_values(frame)
        if isinstance(values, list):
            values = values[1] if len(values) > 1 else values[0]
        return {
            "enabled": True,
            "values": {str(column): float(value) for column, value in zip(frame.columns, values[0])},
        }
    except Exception as exc:
        return {"enabled": False, "values": None, "reason": f"{type(exc).__name__}: {exc}"}
