import joblib, warnings, sklearn
from pathlib import Path
warnings.simplefilter("always")
print("sklearn in this env:", sklearn.__version__)
for f in sorted(Path("model").rglob("*")):
    if f.suffix in {".pkl", ".joblib"}:
        print("\n==", f)
        obj = joblib.load(f)
        print("type:", type(obj))
        if isinstance(obj, dict): print("dict keys:", list(obj))
        if hasattr(obj, "steps"): print("steps:", [n for n, _ in obj.steps])
        print("n_features_in_:", getattr(obj, "n_features_in_", None))
        print("feature_names_in_:", list(getattr(obj, "feature_names_in_", [])) or None)
        print("classes_:", getattr(obj, "classes_", None))