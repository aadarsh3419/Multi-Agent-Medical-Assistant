import math
from typing import Dict, List, Tuple

import pandas as pd

from .constants import (
    DIABETES_MODEL_COLUMNS,
    STROKE_MODEL_COLUMNS,
    CKD_MODEL_COLUMNS,
    CARDIO_MODEL_COLUMNS,
    STROKE_DEFAULTS,
    CARDIO_DEFAULTS,
    CARDIO_CHOLESTEROL_LEVELS,
    CARDIO_GLUCOSE_LEVELS,
)
from .schema import PatientFeatures


def _missing(features: PatientFeatures, names: List[str]) -> List[str]:
    return [name for name in names if getattr(features, name, None) is None]


def _bmi(features: PatientFeatures):
    if features.bmi is not None:
        return features.bmi
    if features.height_cm is not None and features.weight_kg is not None:
        meters = features.height_cm / 100.0
        if meters > 0:
            return features.weight_kg / (meters * meters)
    return None


def _cardio_level(value, levels):
    if value is None:
        return None
    if value < levels[0][0]:
        return levels[0][1]
    if value < levels[1][0]:
        return 2
    return 3


def adapt_diabetes(features: PatientFeatures) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, str]]:
    values = {
        "Pregnancies": features.pregnancies,
        "Glucose": features.glucose_mg_dl,
        "BloodPressure": features.blood_pressure_diastolic,
        "SkinThickness": features.skin_thickness_mm,
        "Insulin": features.insulin_mu_ml,
        "BMI": _bmi(features),
        "DiabetesPedigreeFunction": features.diabetes_pedigree,
        "Age": features.age_years,
    }
    bmi = _bmi(features)
    missing = _missing(features, ["glucose_mg_dl", "age_years", "blood_pressure_diastolic"])
    if bmi is None:
        missing.append("bmi")
    imputed = [
        "SkinThickness" if features.skin_thickness_mm is None else None,
        "Insulin" if features.insulin_mu_ml is None else None,
        "DiabetesPedigreeFunction" if features.diabetes_pedigree is None else None,
        "Pregnancies" if features.pregnancies is None else None,
    ]
    imputed = [name for name in imputed if name]
    return pd.DataFrame([[values[name] for name in DIABETES_MODEL_COLUMNS]], columns=DIABETES_MODEL_COLUMNS), {
        "required_missing": missing,
        "imputed_by_model": imputed,
        "assumed_defaults": [],
    }, {}


def adapt_stroke(features: PatientFeatures) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, str]]:
    bmi = _bmi(features)
    hypertension = features.hypertension
    if hypertension is None:
        systolic = features.ap_hi
        diastolic = features.ap_lo if features.ap_lo is not None else features.blood_pressure_diastolic
        if systolic is not None or diastolic is not None:
            hypertension = (systolic is not None and systolic >= 140) or (diastolic is not None and diastolic >= 90)

    required_names = ["age_years", "avg_glucose_level_mg_dl", "bmi", "hypertension", "heart_disease", "gender", "smoking_status"]
    raw_required = {
        "age_years": features.age_years,
        "avg_glucose_level_mg_dl": features.avg_glucose_level_mg_dl,
        "bmi": bmi,
        "hypertension": hypertension,
        "heart_disease": features.heart_disease,
        "gender": features.gender,
        "smoking_status": features.smoking_status,
    }
    missing = [name for name, value in raw_required.items() if value is None]

    gender = features.gender or "other"
    assumed_defaults = {}
    if features.ever_married is None:
        assumed_defaults["ever_married"] = "No"
    if features.work_type is None:
        assumed_defaults["work_type"] = "Govt_job"
    if features.residence_type is None:
        assumed_defaults["Residence_type"] = "Rural"

    smoking = features.smoking_status or "Unknown"
    values = {
        "age": features.age_years,
        "hypertension": int(hypertension) if hypertension is not None else 0,
        "heart_disease": int(features.heart_disease) if features.heart_disease is not None else 0,
        "avg_glucose_level": features.avg_glucose_level_mg_dl,
        "bmi": bmi,
        "gender_Male": int(gender == "male"),
        "gender_Other": int(gender == "other"),
        "ever_married_Yes": int((features.ever_married or "No") == "Yes"),
        "work_type_Never_worked": int(features.work_type == "Never_worked"),
        "work_type_Private": int(features.work_type == "Private"),
        "work_type_Self-employed": int(features.work_type == "Self-employed"),
        "work_type_children": int(features.work_type == "children"),
        "Residence_type_Urban": int(features.residence_type == "Urban"),
        "smoking_status_formerly smoked": int(smoking == "formerly smoked"),
        "smoking_status_never smoked": int(smoking == "never smoked"),
        "smoking_status_smokes": int(smoking == "smokes"),
    }
    frame = pd.DataFrame([[values[name] for name in STROKE_MODEL_COLUMNS]], columns=STROKE_MODEL_COLUMNS)
    details = {"required_missing": missing, "imputed_by_model": [], "assumed_defaults": [f"{k}: {v}" for k, v in assumed_defaults.items()]}
    return frame, details, assumed_defaults


def adapt_ckd(features: PatientFeatures) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, str]]:
    values = {
        "age": features.age_years,
        "bp": features.bp_mmHg,
        "sg": features.specific_gravity,
        "al": features.albumin,
        "su": features.sugar,
        "rbc": features.rbc,
        "pc": features.pc,
        "pcc": features.pcc,
        "ba": features.ba,
        "bgr": features.blood_glucose_mg_dl,
        "bu": features.blood_urea,
        "sc": features.serum_creatinine,
        "sod": features.sodium,
        "pot": features.potassium,
        "hemo": features.hemoglobin,
        "pcv": features.packed_cell_volume,
        "wbcc": features.wbcc,
        "rbcc": features.rbcc,
        "htn": features.htn,
        "dm": features.dm,
        "cad": features.cad,
        "appet": features.appet,
        "pe": features.pe,
        "ane": features.ane,
    }
    missing = _missing(features, ["age_years", "bp_mmHg", "serum_creatinine", "hemoglobin", "blood_urea", "albumin"])
    model_names = ["age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc", "htn", "dm", "cad", "appet", "pe", "ane"]
    imputed = [model_names[i] for i, value in enumerate([values[name] for name in model_names]) if value is None]
    details = {"required_missing": missing, "imputed_by_model": imputed, "assumed_defaults": []}
    return pd.DataFrame([[values[name] for name in CKD_MODEL_COLUMNS]], columns=CKD_MODEL_COLUMNS), details, {}


def adapt_cardio(features: PatientFeatures) -> Tuple[pd.DataFrame, Dict[str, List[str]], Dict[str, str]]:
    bmi = _bmi(features)
    gender_value = 1 if features.gender != "male" else 2
    cholesterol = features.cholesterol_mg_dl
    glucose = features.glucose_mg_dl_cardio if features.glucose_mg_dl_cardio is not None else features.glucose_mg_dl
    cholesterol_level = _cardio_level(cholesterol, CARDIO_CHOLESTEROL_LEVELS)
    glucose_level = _cardio_level(glucose, CARDIO_GLUCOSE_LEVELS)
    values = {
        "age_years": features.age_years,
        "gender": gender_value,
        "height": features.height_cm,
        "weight": features.weight_kg,
        "bmi": bmi,
        "ap_hi": features.ap_hi,
        "ap_lo": features.ap_lo,
        "cholesterol": cholesterol_level,
        "gluc": glucose_level,
        "smoke": int(features.smoke) if features.smoke is not None else CARDIO_DEFAULTS["smoke"],
        "alco": int(features.alco) if features.alco is not None else CARDIO_DEFAULTS["alco"],
        "active": int(features.active) if features.active is not None else CARDIO_DEFAULTS["active"],
    }
    missing = _missing(features, ["age_years", "gender", "height_cm", "weight_kg", "ap_hi", "ap_lo"])
    if cholesterol is None:
        missing.append("cholesterol_mg_dl")
    if glucose is None:
        missing.append("glucose_mg_dl")
    assumed = {}
    if features.smoke is None:
        assumed["smoke"] = "0"
    if features.alco is None:
        assumed["alco"] = "0"
    if features.active is None:
        assumed["active"] = "1"
    details = {"required_missing": missing, "imputed_by_model": [], "assumed_defaults": [f"{k}: {v}" for k, v in assumed.items()]}
    return pd.DataFrame([[values[name] for name in CARDIO_MODEL_COLUMNS]], columns=CARDIO_MODEL_COLUMNS), details, assumed
