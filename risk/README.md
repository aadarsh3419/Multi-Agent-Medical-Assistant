# Risk assessment module

This module provides screening estimates from four existing machine-learning models. It is not a diagnosis.

## ASSUMPTIONS

- Hypertension is true when systolic pressure is at least 140 mmHg or diastolic pressure is at least 90 mmHg.
- Cardio cholesterol is level 1 below 200 mg/dL, level 2 from 200 to 239 mg/dL, and level 3 at 240 mg/dL or above.
- Cardio glucose is level 1 below 100 mg/dL, level 2 from 100 to 125 mg/dL, and level 3 at 126 mg/dL or above.
- Risk bands are low below 0.33, medium from 0.33 to below 0.66, and high at 0.66 or above.
- Cardio gender coding remains ASSUMPTION: female=1 and male=2 because it is not confirmed by metadata.
- Stroke BMI fill method is TODO and no value is silently filled.
- Diabetes and stroke metrics are not recorded. CKD and cardio metrics are not duplicated here.

## Missing-data rules

- Canonical shared fields are `glucose_mg_dl`, `ap_hi`, `ap_lo`, and `smoke`; systolic/diastolic inputs are not duplicated under alternate names.
- Diabetes requires glucose, BMI, age, and `ap_lo` (the diastolic reading). Other diabetes fields may be missing and are left for the model imputer.
- Stroke requires age, glucose, BMI, `ap_hi`, `ap_lo`, heart disease, gender, and `smoke`. Hypertension is derived from the two BP readings. `smoke` maps to the model's `smoking_status` categories. Missing ever-married, work type, and residence use baseline dummies and are reported.
- CKD requires age, `ap_lo` as blood pressure, serum creatinine, hemoglobin, blood urea, and albumin. Missing required fields skip CKD; remaining missing fields are left for the fitted pipeline imputer.
- Cardio requires age, gender, height, weight, systolic and diastolic pressure, cholesterol, and glucose. Missing smoke, alcohol, and active values use 0, 0, and 1 and are reported.

All model predictions should be interpreted as educational screening estimates and reviewed by a clinician.

## Lab report uploads

The chat UI's **Report** attachment sends PDF and image files to `POST /api/risk/upload`. PDFs are parsed with the existing Docling OCR flow; PNG, JPG, JPEG, and WebP files are sent to the Gemini structured extractor as multimodal input. Extracted values are shown alongside the per-model results so the user can check them against the report. Qualitative urine results are preserved as report observations and are not converted into numeric CKD model inputs. If no values can be read, the app asks for a clearer image or for the values to be typed. The paperclip attachment remains the separate medical-image diagnosis/classification path.
