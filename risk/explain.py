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

FIELD_LABELS = {
    "age_years": "age in years",
    "gender": "gender",
    "height_cm": "height",
    "weight_kg": "weight",
    "glucose_mg_dl": "glucose level",
    "ap_hi": "systolic blood pressure",
    "ap_lo": "diastolic blood pressure",
    "heart_disease": "heart disease history",
    "smoke": "smoking status",
    "cholesterol_mg_dl": "cholesterol level",
}

DISEASE_LABELS = {
    "diabetes": "Diabetes",
    "stroke": "Stroke",
    "cardio": "Cardio",
    "ckd": "Kidney disease",
}

WHAT_IF_LABELS = {
    "weight_kg": "weight",
    "ap_hi": "systolic BP",
    "ap_lo": "diastolic BP",
    "glucose_mg_dl": "glucose",
    "cholesterol_mg_dl": "cholesterol",
}

WHAT_IF_FEATURES_BY_DISEASE = {
    "diabetes": {"weight_kg", "ap_lo", "glucose_mg_dl"},
    "stroke": {"weight_kg", "ap_hi", "ap_lo", "glucose_mg_dl"},
    "cardio": {"weight_kg", "ap_hi", "ap_lo", "glucose_mg_dl", "cholesterol_mg_dl"},
    "ckd": {"ap_lo", "glucose_mg_dl"},
}


def normalize_text_content(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", "")))
            else:
                parts.append(str(getattr(item, "text", item)))
        return "".join(parts)
    return str(content)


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
        modifiable_fields = ("weight_kg", "ap_hi", "ap_lo", "glucose_mg_dl", "cholesterol_mg_dl")
        for field_name in modifiable_fields:
            value = getattr(features, field_name, None)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value == 0:
                continue
            field_results = {}
            for percent in (10, 20):
                changed = features.model_copy(deep=True)
                setattr(changed, field_name, value * (1 + percent / 100.0))
                if field_name == "weight_kg":
                    if features.height_cm is None:
                        continue
                    changed.bmi = None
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
    followup = missing_followup(payload)
    if followup:
        lines.append(followup)
    return "\n".join(lines)


def explain_with_gemini(payload: Dict) -> str:
    prompt = (
        "Explain these risk screening results in simple, calm language for a patient. "
        "Do not diagnose, do not invent numbers, and clearly say that clinical follow-up is needed. "
        "Do not list missing fields or ask for them; the application will ask one follow-up question separately.\n"
        f"Structured result: {payload}"
    )
    try:
        response = make_llm(0.3).invoke(prompt)
        return normalize_text_content(getattr(response, "content", response))
    except Exception:
        return simple_explanation(payload)


def build_explanation(payload: Dict) -> str:
    followup = missing_followup(payload)
    explanation_payload = dict(payload)
    explanation_payload["missing_fields"] = []
    explanation_payload["models_skipped"] = [
        {key: value for key, value in item.items() if key != "missing"}
        for item in payload.get("models_skipped", [])
    ]
    explanation = normalize_text_content(explain_with_gemini(explanation_payload))
    if not followup:
        return explanation
    return f"{explanation.rstrip()} {followup}"


def missing_followup(payload: Dict) -> str:
    close_models = [
        item for item in payload.get("models_skipped", [])
        if item.get("reason") == "missing required fields"
        and len(item.get("missing", [])) <= 2
    ]
    kidney = next((item for item in close_models if item.get("disease") == "ckd"), None)
    if kidney:
        return (
            "For kidney screening, please share a lab report (upload) or the values: "
            "creatinine, hemoglobin, urea, albumin."
        )

    for item in close_models:
        if item.get("disease") == "ckd":
            continue
        missing = item.get("missing", [])
        if missing:
            field = missing[0]
            return f"To continue, what is your {FIELD_LABELS.get(field, field.replace('_', ' '))}?"
    return ""


def format_risk_response(payload: Dict) -> str:
    lines = ["**Risk results**"]
    skipped = {item["disease"]: item for item in payload.get("models_skipped", [])}
    for disease in ("diabetes", "stroke", "cardio", "ckd"):
        result = payload.get("results", {}).get(disease)
        label = DISEASE_LABELS[disease]
        if result is not None:
            lines.append(
                f"- **{label}**: {result['risk_band']} risk "
                f"({result['probability'] * 100:.1f}%)."
            )
            if disease == "diabetes" and result.get("imputed_by_model"):
                lines.append(
                    "- Imputed by the model: "
                    + ", ".join(result["imputed_by_model"])
                    + "."
                )
        elif disease in skipped:
            item = skipped[disease]
            reason = item.get("reason", "unavailable")
            missing = item.get("missing", [])
            if missing and disease != "ckd":
                reason += ": " + ", ".join(missing)
            elif disease == "ckd" and reason == "missing required fields":
                reason = "kidney lab results incomplete"
            lines.append(f"- **{label}**: skipped — {reason}.")

    lines.extend(["", "**What if**", "| Disease | Feature | Change | New risk | Difference |", "|---|---|---:|---:|---:|"])
    what_if = payload.get("what_if", {})
    table_rows = []
    for disease in ("diabetes", "stroke", "cardio", "ckd"):
        disease_result = what_if.get(disease, {})
        changes = disease_result.get("changes", {})
        for field_name, field_label in WHAT_IF_LABELS.items():
            if field_name not in WHAT_IF_FEATURES_BY_DISEASE[disease]:
                continue
            field_changes = changes.get(field_name)
            if not field_changes:
                continue
            change_text = []
            for percent in ("+10%", "+20%"):
                estimate = field_changes.get(percent)
                if estimate is None:
                    continue
                probability = estimate["probability"] * 100
                delta = estimate["probability_change"] * 100
                if round(delta, 1) == 0:
                    continue
                table_rows.append(
                    f"| {DISEASE_LABELS[disease]} | {field_label} | {percent} "
                    f"| {probability:.1f}% | {delta:+.1f} pp |"
                )
    if table_rows:
        lines.extend(table_rows)
    else:
        lines.append("| No non-zero estimates | - | - | - | - |")

    lines.extend(["", "**Missing fields**"])
    missing_lines = []
    for disease in ("diabetes", "stroke", "cardio", "ckd"):
        item = skipped.get(disease, {})
        missing = item.get("missing", [])
        if not missing:
            continue
        if disease == "ckd":
            missing_lines.append("- Kidney screening lab results are incomplete.")
        else:
            missing_lines.append(f"- {DISEASE_LABELS[disease]}: " + ", ".join(missing) + ".")
    lines.extend(missing_lines or ["- None."])

    lines.extend([
        "",
        "**Disclaimer**: These are model-based screening estimates, not a diagnosis. "
        "Please consult a healthcare professional.",
    ])
    followup = missing_followup(payload)
    if followup:
        lines.extend(["", followup])
    return "\n".join(lines)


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
