from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PatientFeatures(BaseModel):
    age_years: Optional[float] = Field(default=None, ge=0, le=120)
    pregnancies: Optional[int] = Field(default=None, ge=0, le=30)
    gender: Optional[Literal["female", "male", "other"]] = None
    height_cm: Optional[float] = Field(default=None, ge=50, le=260)
    weight_kg: Optional[float] = Field(default=None, ge=1, le=500)
    bmi: Optional[float] = Field(default=None, ge=8, le=100)
    glucose_mg_dl: Optional[float] = Field(default=None, ge=20, le=1000)
    avg_glucose_level_mg_dl: Optional[float] = Field(default=None, ge=20, le=1000)
    blood_pressure_diastolic: Optional[float] = Field(default=None, ge=30, le=180)
    ap_hi: Optional[float] = Field(default=None, ge=60, le=260)
    ap_lo: Optional[float] = Field(default=None, ge=30, le=180)
    bp_mmHg: Optional[float] = Field(default=None, ge=60, le=260)
    skin_thickness_mm: Optional[float] = Field(default=None, ge=0, le=100)
    insulin_mu_ml: Optional[float] = Field(default=None, ge=0, le=1000)
    diabetes_pedigree: Optional[float] = Field(default=None, ge=0, le=10)
    hypertension: Optional[bool] = None
    heart_disease: Optional[bool] = None
    ever_married: Optional[Literal["Yes", "No"]] = None
    work_type: Optional[Literal["Never_worked", "Private", "Self-employed", "children", "Govt_job"]] = None
    residence_type: Optional[Literal["Urban", "Rural"]] = None
    smoking_status: Optional[Literal["formerly smoked", "never smoked", "smokes", "Unknown"]] = None

    specific_gravity: Optional[float] = Field(default=None, ge=1, le=1.040)
    albumin: Optional[float] = Field(default=None, ge=0, le=5)
    sugar: Optional[float] = Field(default=None, ge=0, le=5)
    rbc: Optional[Literal["normal", "abnormal"]] = None
    pc: Optional[Literal["normal", "abnormal"]] = None
    pcc: Optional[Literal["present", "notpresent"]] = None
    ba: Optional[Literal["present", "notpresent"]] = None
    blood_glucose_mg_dl: Optional[float] = Field(default=None, ge=20, le=1000)
    blood_urea: Optional[float] = Field(default=None, ge=0, le=300)
    serum_creatinine: Optional[float] = Field(default=None, ge=0, le=30)
    sodium: Optional[float] = Field(default=None, ge=100, le=180)
    potassium: Optional[float] = Field(default=None, ge=1, le=10)
    hemoglobin: Optional[float] = Field(default=None, ge=2, le=25)
    packed_cell_volume: Optional[float] = Field(default=None, ge=10, le=70)
    wbcc: Optional[float] = Field(default=None, ge=1000, le=30000)
    rbcc: Optional[float] = Field(default=None, ge=1, le=8)
    htn: Optional[Literal["yes", "no"]] = None
    dm: Optional[Literal["yes", "no"]] = None
    cad: Optional[Literal["yes", "no"]] = None
    appet: Optional[Literal["good", "poor"]] = None
    pe: Optional[Literal["yes", "no"]] = None
    ane: Optional[Literal["yes", "no"]] = None

    cholesterol_mg_dl: Optional[float] = Field(default=None, ge=50, le=1000)
    glucose_mg_dl_cardio: Optional[float] = Field(default=None, ge=50, le=1000)
    smoke: Optional[bool] = None
    alco: Optional[bool] = None
    active: Optional[bool] = None

    @field_validator("gender", mode="before")
    @classmethod
    def normalize_gender(cls, value):
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"m", "male", "man"}:
                return "male"
            if normalized in {"f", "female", "woman"}:
                return "female"
        return value
