from pathlib import Path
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
        glucose_mg_dl_cardio=90,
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
    assert "blood_pressure_diastolic" in diabetes["missing"]


def test_stroke_baseline_dummies():
    features = PatientFeatures(
        age_years=60,
        avg_glucose_level_mg_dl=100,
        bmi=25,
        hypertension=False,
        heart_disease=False,
        gender="female",
        smoking_status="Unknown",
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
        bp_mmHg=80,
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
                blood_pressure_diastolic=80,
                bmi=27,
            ),
        ),
        (
            "stroke",
            PatientFeatures(
                age_years=65,
                avg_glucose_level_mg_dl=105,
                bmi=27,
                hypertension=False,
                heart_disease=False,
                gender="female",
                smoking_status="never smoked",
            ),
        ),
        (
            "ckd",
            PatientFeatures(
                age_years=55,
                bp_mmHg=80,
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
        glucose_mg_dl=110,
        avg_glucose_level_mg_dl=105,
        blood_pressure_diastolic=80,
        bmi=27,
        height_cm=165,
        weight_kg=70,
        ap_hi=120,
        ap_lo=80,
        cholesterol_mg_dl=180,
        glucose_mg_dl_cardio=90,
        heart_disease=False,
        hypertension=False,
        smoking_status="never smoked",
        bp_mmHg=80,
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
