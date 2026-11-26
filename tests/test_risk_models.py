from pathlib import Path
import logging
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

from risk.adapters import adapt_cardio, adapt_ckd, adapt_diabetes, adapt_stroke
from risk.explain import what_if
from risk.registry import REGISTRY, ModelRegistry
from risk.schema import PatientFeatures
from risk.service import RiskService


def test_cardio_known_row():
    features = PatientFeatures(
        age_years=50,
        gender="female",
        height_cm=165,
        weight_kg=70,
        ap_hi=120,
        ap_lo=80,
        cholesterol_mg_dl=180,
        glucose_mg_dl=90,
        smoke=False,
        alco=False,
        active=True,
    )
    frame, details, _ = adapt_cardio(features)
    assert frame.columns.tolist() == [
        "age_years", "gender", "height", "weight", "bmi",
        "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active",
    ]
    assert abs(frame.iloc[0]["bmi"] - 25.7) < 0.02
    probabilities = REGISTRY.get("cardio").predict_proba(frame)[0]
    assert abs(probabilities[0] - 0.7761431932449341) < 1e-6
    assert abs(probabilities[1] - 0.2238568216562271) < 1e-6


def test_diabetes_missing_required_is_reported():
    payload = RiskService().run(PatientFeatures(age_years=40))
    diabetes = next(
        item for item in payload["models_skipped"] if item["disease"] == "diabetes"
    )
    assert "glucose_mg_dl" in diabetes["missing"]
    assert "bmi" in diabetes["missing"]
    assert "ap_lo" in diabetes["missing"]


def test_stroke_baseline_dummies():
    features = PatientFeatures(
        age_years=60,
        ap_hi=120,
        ap_lo=80,
        glucose_mg_dl=100,
        bmi=25,
        heart_disease=False,
        gender="female",
        smoke=False,
    )
    frame, details, _ = adapt_stroke(features)
    assert frame.columns.tolist() == [
        "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
        "gender_Male", "gender_Other", "ever_married_Yes",
        "work_type_Never_worked", "work_type_Private",
        "work_type_Self-employed", "work_type_children",
        "Residence_type_Urban", "smoking_status_formerly smoked",
        "smoking_status_never smoked", "smoking_status_smokes",
    ]
    assert "ever_married: No" in details["assumed_defaults"]


def test_ckd_columns_and_missing_skip():
    features = PatientFeatures(
        age_years=55,
        ap_hi=120,
        ap_lo=80,
        serum_creatinine=1.1,
        hemoglobin=14,
        blood_urea=40,
        albumin=1,
    )
    frame, details, _ = adapt_ckd(features)
    assert frame.columns.tolist() == [
        "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
        "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc",
        "rbcc", "htn", "dm", "cad", "appet", "pe", "ane",
    ]
    assert "sg" in details["imputed_by_model"]


@pytest.mark.parametrize(
    ("disease", "features"),
    [
        (
            "diabetes",
            PatientFeatures(
                age_years=45,
                pregnancies=2,
                glucose_mg_dl=110,
                ap_lo=80,
                bmi=27,
            ),
        ),
        (
            "stroke",
            PatientFeatures(
                age_years=65,
                ap_hi=120,
                ap_lo=80,
                glucose_mg_dl=105,
                bmi=27,
                heart_disease=False,
                gender="female",
                smoke=False,
            ),
        ),
        (
            "ckd",
            PatientFeatures(
                age_years=55,
                ap_hi=120,
                ap_lo=80,
                serum_creatinine=1.1,
                hemoglobin=14,
                blood_urea=40,
                albumin=1,
            ),
        ),
    ],
)
def test_valid_diabetes_stroke_and_ckd_samples_return_probability(disease, features):
    payload = RiskService().run(features)
    assert disease in payload["models_ran"]
    probability = payload["results"][disease]["probability"]
    assert 0 <= probability <= 1


def test_what_if_twenty_percent_glucose_returns_for_every_runnable_model():
    features = PatientFeatures(
        age_years=50,
        gender="female",
        pregnancies=2,
        glucose_mg_dl=105,
        bmi=27,
        height_cm=165,
        weight_kg=70,
        ap_hi=120,
        ap_lo=80,
        cholesterol_mg_dl=180,
        heart_disease=False,
        smoke=False,
        serum_creatinine=1.1,
        hemoglobin=14,
        blood_urea=40,
        albumin=1,
    )
    payload = RiskService().run(features)
    changes = what_if(features, payload["models_ran"])

    assert payload["models_ran"]
    for disease in payload["models_ran"]:
        assert disease in changes
        assert changes[disease]["changes"]
        assert "age_years" not in changes[disease]["changes"]
        assert "height_cm" not in changes[disease]["changes"]
        assert any(
            "+20%" in field_changes
            for field_changes in changes[disease]["changes"].values()
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [("age_years", 500), ("ap_hi", 16000)],
)
def test_range_validation_rejects_invalid_values(field_name, invalid_value):
    with pytest.raises(ValidationError):
        PatientFeatures(**{field_name: invalid_value})


def test_extractor_with_mocked_llm_returns_patient_features():
    expected = PatientFeatures(
        age_years=45,
        glucose_mg_dl=110,
        bmi=27,
    )
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch("risk.extractor.make_extractor_llm", return_value=mock_llm):
        from risk.extractor import extract_features

        extracted = extract_features("Age 45, glucose 110 mg/dL, BMI 27")

    assert isinstance(extracted, PatientFeatures)
    assert extracted == expected


def test_image_extractor_sends_report_image_to_multimodal_llm(tmp_path):
    from risk.extractor import extract_features_from_image

    image_path = tmp_path / "lab-report.png"
    image_path.write_bytes(b"test image bytes")
    expected = PatientFeatures(
        age_years=73,
        gender="male",
        urine_volume_ml=20,
        urine_colour="straw",
        urine_appearance="clear",
        urine_reaction="acidic",
        urine_sugar_result="+++",
        urine_albumin_result="faint trace",
        urine_phosphates_result="absent",
        urine_pus_cells_per_hpf="1-2",
        urine_epithelial_cells_per_hpf="1-2",
        urine_casts_result="nil",
    )
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected
    mock_llm.with_structured_output.return_value = mock_structured_llm

    with patch("risk.extractor.make_extractor_llm", return_value=mock_llm):
        extracted = extract_features_from_image(str(image_path))

    message = mock_structured_llm.invoke.call_args.args[0][0]
    assert extracted == expected
    assert "clearly legible health measurements" in message.content[0]["text"]
    assert "Never convert qualitative results" in message.content[0]["text"]
    assert message.content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert extracted.sugar is None
    assert extracted.albumin is None


def test_image_upload_with_no_extracted_values_returns_clear_error(tmp_path, monkeypatch):
    from risk.file_processing import extract_from_upload

    image_path = tmp_path / "unclear-report.png"
    image_path.write_bytes(b"test image bytes")
    monkeypatch.setattr(
        "risk.file_processing.extract_features_from_image",
        lambda _path: PatientFeatures(),
    )

    with pytest.raises(RuntimeError, match="No health values could be read"):
        extract_from_upload(str(image_path))


def test_risk_upload_endpoint_returns_extracted_values_and_formatted_results(monkeypatch):
    from fastapi.testclient import TestClient

    import app as app_module

    features = PatientFeatures(
        age_years=55,
        gender="female",
        height_cm=160,
        weight_kg=80,
        glucose_mg_dl=180,
        ap_hi=150,
        ap_lo=95,
        heart_disease=False,
        cholesterol_mg_dl=250,
        smoke=False,
        urine_sugar_result="+++",
        urine_albumin_result="faint trace",
    )
    monkeypatch.setattr(
        "risk.file_processing.extract_from_upload",
        lambda _path: features,
    )
    monkeypatch.setattr(
        "risk.explain.build_explanation",
        lambda _payload: "Simple screening explanation.",
    )

    with TestClient(app_module.app) as client:
        response = client.post(
            "/api/risk/upload",
            files={"file": ("lab-report.png", b"test image bytes", "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["features"]["glucose_mg_dl"] == 180
    assert payload["features"]["ap_lo"] == 95
    assert payload["features"]["urine_sugar_result"] == "+++"
    assert payload["features"]["urine_albumin_result"] == "faint trace"
    assert payload["risk"]["models_ran"]
    assert "**Diabetes**:" in payload["response"]
    assert "**Cardio**:" in payload["response"]


def test_missing_model_file_disables_only_that_disease(tmp_path):
    root = Path(__file__).resolve().parent.parent
    registry = ModelRegistry({
        "diabetes": tmp_path / "missing-diabetes.pkl",
        "stroke": root / "model" / "stroke" / "model.pkl",
        "ckd": root / "model" / "ckd" / "model.joblib",
        "cardio": root / "model" / "cardio" / "pipeline.joblib",
    })

    assert "diabetes" not in registry.models
    assert "stroke" in registry.models
    assert "ckd" in registry.models
    assert "cardio" in registry.models
    assert "diabetes" in registry.errors


def _extract_from_mocked_llm(text):
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()
    features_by_text = {
        "55 saal female, BP 150/95, glucose 180, height 160 cm, weight 80 kg, cholesterol 250":
            PatientFeatures(
                age_years=55,
                gender="female",
                ap_hi=150,
                ap_lo=95,
                glucose_mg_dl=180,
                height_cm=160,
                weight_kg=80,
                cholesterol_mg_dl=250,
            ),
    }
    mock_structured_llm.invoke.return_value = features_by_text.get(
        text,
        PatientFeatures(
            age_years=55,
            gender="female",
            ap_hi=150,
            ap_lo=95,
            glucose_mg_dl=180,
            height_cm=160,
            weight_kg=80,
            cholesterol_mg_dl=250,
            heart_disease=False,
            smoke=False,
        ),
    )
    mock_llm.with_structured_output.return_value = mock_structured_llm
    with patch("risk.extractor.make_extractor_llm", return_value=mock_llm):
        from risk.extractor import extract_features

        return extract_features(text)


def test_lab_text_runs_cardio_and_diabetes():
    text = "55 saal female, BP 150/95, glucose 180, height 160 cm, weight 80 kg, cholesterol 250"
    features = _extract_from_mocked_llm(text)
    payload = RiskService().run(features)

    assert "cardio" in payload["models_ran"]
    assert "diabetes" in payload["models_ran"]


def test_lab_text_with_heart_and_smoking_runs_stroke_too():
    text = (
        "55 saal female, BP 150/95, glucose 180, height 160 cm, weight 80 kg, "
        "cholesterol 250, no heart disease, non-smoker"
    )
    features = _extract_from_mocked_llm(text)
    payload = RiskService().run(features)

    assert "cardio" in payload["models_ran"]
    assert "diabetes" in payload["models_ran"]
    assert "stroke" in payload["models_ran"]


def test_exact_extractor_output_runs_cardio_diabetes_and_stroke():
    extracted_output = {
        "age_years": 55,
        "gender": "female",
        "height_cm": 160,
        "weight_kg": 80,
        "glucose_mg_dl": 180,
        "ap_hi": 150,
        "ap_lo": 95,
        "heart_disease": False,
        "cholesterol_mg_dl": 250,
        "smoke": False,
    }
    mock_llm = MagicMock()
    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = extracted_output
    mock_llm.with_structured_output.return_value = mock_structured_llm
    with patch("risk.extractor.make_extractor_llm", return_value=mock_llm):
        from risk.extractor import extract_features

        features = extract_features("55-year-old woman with BP 150/95 and listed results")

    diabetes_frame, _, _ = adapt_diabetes(features)
    stroke_frame, _, _ = adapt_stroke(features)
    ckd_frame, _, _ = adapt_ckd(features)
    cardio_frame, _, _ = adapt_cardio(features)
    assert diabetes_frame.loc[0, "BloodPressure"] == 95
    assert stroke_frame.loc[0, "hypertension"] == 1
    assert stroke_frame.loc[0, "avg_glucose_level"] == 180
    assert stroke_frame.loc[0, "smoking_status_never smoked"] == 1
    assert ckd_frame.loc[0, "bp"] == 95
    assert cardio_frame.loc[0, "gluc"] == 3

    payload = RiskService().run(features)
    assert {"cardio", "diabetes", "stroke"}.issubset(payload["models_ran"])


def test_chat_path_handles_mocked_risk_extractor(monkeypatch):
    from fastapi.testclient import TestClient
    from langchain_core.runnables import RunnableLambda

    import agents.agent_decision as decision
    import app as app_module
    from agents.agent_decision import AgentDecisionSchema

    class RiskRouter(RunnableLambda):
        def with_structured_output(self, _schema):
            return self

    router = RiskRouter(
        lambda _input: AgentDecisionSchema(
            agent="RISK_AGENT",
            reasoning="A risk assessment was requested.",
            confidence=1.0,
        )
    )
    monkeypatch.setattr(decision.config.agent_decision, "llm", router)
    monkeypatch.setattr(
        decision.LocalGuardrails,
        "check_input",
        lambda _self, _text: (True, "SAFE"),
    )
    monkeypatch.setattr(
        decision.LocalGuardrails,
        "check_output",
        lambda *_args: pytest.fail("Risk output must bypass the output guardrail"),
    )
    monkeypatch.setattr(
        "risk.extractor.extract_features",
        lambda _text: PatientFeatures(
            age_years=55,
            gender="female",
            height_cm=160,
            weight_kg=80,
            glucose_mg_dl=180,
            ap_hi=150,
            ap_lo=95,
            heart_disease=False,
            cholesterol_mg_dl=250,
            smoke=False,
        ),
    )
    monkeypatch.setattr(
        "risk.explain.explain_with_gemini",
        lambda _payload: [{"text": "Simple risk explanation."}],
    )
    monkeypatch.setattr(decision, "thread_config", {"configurable": {"thread_id": "risk-chat-test"}})
    client = TestClient(app_module.app)

    response = client.post("/chat", json={"query": "Please assess my disease risk"})

    assert response.status_code == 200
    assert response.json()["agent"] == "RISK_AGENT"
    assert "**Diabetes**:" in response.json()["response"]
    assert "**Cardio**:" in response.json()["response"]


def test_explanation_is_always_a_string():
    from risk.explain import simple_explanation

    explanation = simple_explanation({
        "results": {
            "cardio": {"probability": 0.2, "risk_band": "low"},
        },
        "models_skipped": [],
        "missing_fields": [],
    })
    assert isinstance(explanation, str)


def test_missing_fields_prompt_for_one_value_only():
    from risk.explain import build_explanation

    payload = {
        "results": {},
        "models_ran": [],
        "models_skipped": [
            {"disease": "diabetes", "reason": "missing required fields", "missing": ["ap_lo", "bmi"]}
        ],
        "missing_fields": ["ap_lo", "bmi"],
    }
    with patch("risk.explain.explain_with_gemini", return_value="Some models need more information."):
        explanation = build_explanation(payload)

    assert explanation.endswith("To continue, what is your diastolic blood pressure?")
    assert "bmi" not in explanation


def test_kidney_followup_uses_lab_report_instruction_only_when_close():
    from risk.explain import missing_followup

    close = {
        "models_skipped": [
            {"disease": "ckd", "reason": "missing required fields", "missing": ["albumin", "serum_creatinine"]}
        ],
    }
    not_close = {
        "models_skipped": [
            {
                "disease": "ckd",
                "reason": "missing required fields",
                "missing": ["albumin", "serum_creatinine", "hemoglobin"],
            }
        ],
    }
    assert missing_followup(close) == (
        "For kidney screening, please share a lab report (upload) or the values: "
        "creatinine, hemoglobin, urea, albumin."
    )
    assert missing_followup(not_close) == ""


def test_chat_risk_response_lists_computed_results_and_supported_what_if_fields():
    from risk.explain import format_risk_response

    response = format_risk_response({
        "results": {
            "diabetes": {"risk_band": "medium", "probability": 0.6},
            "cardio": {"risk_band": "low", "probability": 0.224},
        },
        "models_skipped": [
            {"disease": "stroke", "reason": "missing required fields", "missing": ["heart_disease"]}
        ],
        "what_if": {
            "cardio": {
                "changes": {
                    "weight_kg": {
                        "+10%": {"probability": 0.25, "probability_change": 0.026},
                        "+20%": {"probability": 0.29, "probability_change": 0.066},
                    },
                    "age_years": {
                        "+10%": {"probability": 0.8, "probability_change": 0.576},
                    },
                },
            },
        },
        "explanation": "Computed using the provided values.",
    })

    assert "**Diabetes**: medium risk (60.0%)." in response
    assert "**Stroke**: skipped — missing required fields: heart_disease." in response
    assert "**Cardio**: low risk (22.4%)." in response
    assert "- Cardio, weight +10%: 25.0% (+2.6 pp)" in response
    assert "age_years" not in response


def test_chat_what_if_filters_unused_and_zero_change_features():
    from risk.explain import format_risk_response

    response = format_risk_response({
        "results": {
            "diabetes": {
                "risk_band": "low",
                "probability": 0.2,
                "imputed_by_model": ["Insulin", "SkinThickness"],
            },
        },
        "models_skipped": [],
        "what_if": {
            "diabetes": {
                "changes": {
                    "glucose_mg_dl": {
                        "+10%": {"probability": 0.2, "probability_change": 0.0},
                        "+20%": {"probability": 0.25, "probability_change": 0.05},
                    },
                    "ap_lo": {
                        "+10%": {"probability": 0.22, "probability_change": 0.02},
                    },
                    "ap_hi": {
                        "+20%": {"probability": 0.8, "probability_change": 0.6},
                    },
                    "cholesterol_mg_dl": {
                        "+20%": {"probability": 0.8, "probability_change": 0.6},
                    },
                },
            },
        },
    })

    assert "- Diabetes, glucose +20%: 25.0% (+5.0 pp)" in response
    assert "- Diabetes, glucose +10%" not in response
    assert "- Diabetes, diastolic BP +10%:" in response
    assert "systolic BP" not in response
    assert "cholesterol" not in response
    assert "Imputed by the model: Insulin, SkinThickness." in response
    assert response.index("**Missing fields**") < response.index("**Disclaimer**")


def test_chat_format_places_single_kidney_followup_at_the_end():
    from risk.explain import format_risk_response

    response = format_risk_response({
        "results": {},
        "models_skipped": [
            {
                "disease": "ckd",
                "reason": "missing required fields",
                "missing": ["albumin", "serum_creatinine"],
            },
        ],
        "what_if": {},
    })

    assert response.endswith(
        "For kidney screening, please share a lab report (upload) or the values: "
        "creatinine, hemoglobin, urea, albumin."
    )
    assert "albumin, serum_creatinine" not in response


def test_all_risk_models_are_loaded_during_app_initialization():
    import app as app_module

    assert app_module.RISK_MODEL_REGISTRY is REGISTRY
    assert {"diabetes", "stroke", "ckd", "cardio"}.issubset(REGISTRY.models)


def test_chat_extractor_receives_full_message_and_keeps_age_and_gender(monkeypatch, caplog):
    from fastapi.testclient import TestClient
    from langchain_core.runnables import RunnableLambda

    import agents.agent_decision as decision
    import app as app_module
    from agents.agent_decision import AgentDecisionSchema

    class RiskRouter(RunnableLambda):
        def with_structured_output(self, _schema):
            return self

    router = RiskRouter(
        lambda _input: AgentDecisionSchema(
            agent="RISK_AGENT",
            reasoning="A risk assessment was requested.",
            confidence=1.0,
        )
    )
    monkeypatch.setattr(decision.config.agent_decision, "llm", router)
    monkeypatch.setattr(
        decision.LocalGuardrails,
        "check_input",
        lambda _self, _text: (True, "SAFE"),
    )
    monkeypatch.setattr(
        decision.LocalGuardrails,
        "check_output",
        lambda _self, output, _user_input: output,
    )

    user_text = "Main 55 saal ki female hoon, BP 150/95..."
    expected_features = {
        "age_years": None,
        "gender": "female",
        "height_cm": 160,
        "weight_kg": 80,
        "glucose_mg_dl": 180,
        "ap_hi": 150,
        "ap_lo": 95,
        "heart_disease": False,
        "cholesterol_mg_dl": 250,
        "smoke": False,
    }
    mock_llm = MagicMock()
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = expected_features
    mock_llm.with_structured_output.return_value = structured_llm
    monkeypatch.setattr("risk.extractor.make_extractor_llm", lambda: mock_llm)
    monkeypatch.setattr(
        "risk.explain.explain_with_gemini",
        lambda _payload: "This is a screening estimate.",
    )
    monkeypatch.setattr(
        decision,
        "thread_config",
        {"configurable": {"thread_id": "risk-chat-age-gender-test"}},
    )

    caplog.set_level(logging.INFO)
    with TestClient(app_module.app) as client:
        response = client.post("/chat", json={"query": user_text})

    assert response.status_code == 200
    assert response.json()["agent"] == "RISK_AGENT"
    assert "**Diabetes**:" in response.json()["response"]
    assert "**Cardio**:" in response.json()["response"]
    assert "55.0" in caplog.text
    assert "'gender': 'female'" in caplog.text
    extraction_prompt = structured_llm.invoke.call_args.args[0]
    assert extraction_prompt.endswith(f"Text:\n{user_text}\n")
    assert "Extracted risk PatientFeatures" in caplog.text
    assert "Using regex age fallback for extracted age_years=55.0" in caplog.text


@pytest.mark.parametrize(
    "text",
    [
        "Main 55 saal ki female hoon",
        "I am 55 years old",
        "age 55",
        "umar 55",
    ],
)
def test_extractor_falls_back_to_age_patterns_when_llm_age_is_null(text, caplog):
    mock_llm = MagicMock()
    structured_llm = MagicMock()
    structured_llm.invoke.return_value = {"age_years": None, "gender": "female"}
    mock_llm.with_structured_output.return_value = structured_llm

    caplog.set_level(logging.INFO)
    with patch("risk.extractor.make_extractor_llm", return_value=mock_llm):
        from risk.extractor import extract_features

        features = extract_features(text)

    assert features.age_years == 55
    assert "Using regex age fallback" in caplog.text
