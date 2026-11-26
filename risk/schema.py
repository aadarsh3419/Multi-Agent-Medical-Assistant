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
    ap_hi: Optional[float] = Field(default=None, ge=60, le=260)
    ap_lo: Optional[float] = Field(default=None, ge=30, le=180)
    skin_thickness_mm: Optional[float] = Field(default=None, ge=0, le=100)
    insulin_mu_ml: Optional[float] = Field(default=None, ge=0, le=1000)
    diabetes_pedigree: Optional[float] = Field(default=None, ge=0, le=10)
    heart_disease: Optional[bool] = None
    ever_married: Optional[Literal["Yes", "No"]] = None
    work_type: Optional[Literal["Never_worked", "Private", "Self-employed", "children", "Govt_job"]] = None
    residence_type: Optional[Literal["Urban", "Rural"]] = None
    specific_gravity: Optional[float] = Field(default=None, ge=1, le=1.040)
    albumin: Optional[float] = Field(default=None, ge=0, le=5)
    sugar: Optional[float] = Field(default=None, ge=0, le=5)
    rbc: Optional[Literal["normal", "abnormal"]] = None
    pc: Optional[Literal["normal", "abnormal"]] = None
    pcc: Optional[Literal["present", "notpresent"]] = None
    ba: Optional[Literal["present", "notpresent"]] = None
    blood_urea: Optional[float] = Field(default=None, ge=0, le=300)
    serum_creatinine: Optional[float] = Field(default=None, ge=0, le=30)
    sodium: Optional[float] = Field(default=None, ge=100, le=180)
    potassium: Optional[float] = Field(default=None, ge=1, le=10)
    hemoglobin: Optional[float] = Field(default=None, ge=2, le=25)
    packed_cell_volume: Optional[float] = Field(default=None, ge=10, le=70)
    wbcc: Optional[float] = Field(default=None, ge=1000, le=30000)
    rbcc: Optional[float] = Field(default=None, ge=1, le=8)
    urine_volume_ml: Optional[float] = Field(default=None, ge=0, le=10000)
    urine_colour: Optional[str] = None
    urine_appearance: Optional[str] = None
    urine_reaction: Optional[str] = None
    urine_sugar_result: Optional[str] = None
    urine_albumin_result: Optional[str] = None
    urine_phosphates_result: Optional[str] = None
    urine_pus_cells_per_hpf: Optional[str] = None
    urine_epithelial_cells_per_hpf: Optional[str] = None
    urine_casts_result: Optional[str] = None
    htn: Optional[Literal["yes", "no"]] = None
    dm: Optional[Literal["yes", "no"]] = None
    cad: Optional[Literal["yes", "no"]] = None
    appet: Optional[Literal["good", "poor"]] = None
    pe: Optional[Literal["yes", "no"]] = None
    ane: Optional[Literal["yes", "no"]] = None

    cholesterol_mg_dl: Optional[float] = Field(default=None, ge=50, le=1000)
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
