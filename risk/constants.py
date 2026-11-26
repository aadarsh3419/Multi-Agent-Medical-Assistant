from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ASSUMPTION: systolic/diastolic hypertension threshold.
HYPERTENSION_AP_HIGH_MIN = 140
HYPERTENSION_AP_LOW_MIN = 90

# ASSUMPTION: cardio cholesterol levels use standard mg/dL categories.
CARDIO_CHOLESTEROL_LEVELS = ((200, 1), (240, 2))

# ASSUMPTION: cardio glucose levels use mg/dL categories.
CARDIO_GLUCOSE_LEVELS = ((100, 1), (126, 2))

# ASSUMPTION: reported probabilities use these bands.
RISK_BANDS = (("low", 0.33), ("medium", 0.66), ("high", 1.0))

# ASSUMPTION: this coding is retained as one constant until confirmed.
CARDIO_GENDER_CODING = {"female": 1, "male": 2}
CARDIO_GENDER_DEFAULT = 1

DIABETES_REQUIRED = ["glucose_mg_dl", "bmi", "age_years", "blood_pressure_diastolic"]
DIABETES_MODEL_COLUMNS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]

STROKE_REQUIRED = [
    "age_years", "avg_glucose_level_mg_dl", "bmi", "hypertension",
    "heart_disease", "gender", "smoking_status",
]
STROKE_MODEL_COLUMNS = [
    "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
    "gender_Male", "gender_Other", "ever_married_Yes",
    "work_type_Never_worked", "work_type_Private",
    "work_type_Self-employed", "work_type_children",
    "Residence_type_Urban", "smoking_status_formerly smoked",
    "smoking_status_never smoked", "smoking_status_smokes",
]

# ASSUMPTION: baseline is used for unknown categorical fields.
STROKE_DEFAULTS = {
    "ever_married": "No",
    "work_type": "Govt_job",
    "residence_type": "Rural",
}

# UNKNOWN: stroke BMI fill method; no silent fill is made.
STROKE_BMI_FILL_METHOD = "TODO"

CKD_REQUIRED = [
    "age_years", "bp_mmHg", "serum_creatinine", "hemoglobin",
    "blood_urea", "albumin",
]
CKD_MODEL_COLUMNS = [
    "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba",
    "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc",
    "rbcc", "htn", "dm", "cad", "appet", "pe", "ane",
]

CARDIO_REQUIRED = [
    "age_years", "gender", "height_cm", "weight_kg",
    "ap_hi", "ap_lo", "cholesterol_mg_dl", "glucose_mg_dl",
]
CARDIO_MODEL_COLUMNS = [
    "age_years", "gender", "height", "weight", "bmi",
    "ap_hi", "ap_lo", "cholesterol", "gluc", "smoke", "alco", "active",
]

# ASSUMPTION: defaults for optional cardio lifestyle fields.
CARDIO_DEFAULTS = {"smoke": 0, "alco": 0, "active": 1}
