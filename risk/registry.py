import logging
import warnings
from pathlib import Path
from typing import Any, Dict

import joblib


LOGGER = logging.getLogger(__name__)


class ModelRegistry:
    def __init__(self, model_paths: Dict[str, Path]):
        self.models: Dict[str, Any] = {}
        self.errors: Dict[str, str] = {}
        self._load(model_paths)

    def _load(self, model_paths: Dict[str, Path]):
        for disease, path in model_paths.items():
            try:
                if not Path(path).is_file():
                    raise FileNotFoundError(str(path))
                with warnings.catch_warnings():
                    if disease == "cardio":
                        warnings.filterwarnings(
                            "once",
                            message=".*XGBoost.*",
                            category=UserWarning,
                        )
                    model = joblib.load(path)
                self.models[disease] = model
                LOGGER.info("Loaded risk model: %s", disease)
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                self.errors[disease] = message
                LOGGER.error("Risk model disabled for %s: %s", disease, message)

    def get(self, disease: str):
        return self.models.get(disease)


def build_default_registry():
    root = Path(__file__).resolve().parent.parent
    return ModelRegistry({
        "diabetes": root / "model" / "diabetes" / "model.pkl",
        "stroke": root / "model" / "stroke" / "model.pkl",
        "ckd": root / "model" / "ckd" / "model.joblib",
        "cardio": root / "model" / "cardio" / "pipeline.joblib",
    })


REGISTRY = build_default_registry()
