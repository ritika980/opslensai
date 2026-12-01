"""Load trained model bundles and classify new incident descriptions."""

from pathlib import Path

import joblib

from src.preprocessing import clean_description
from src.train_model import DEFAULT_MODELS_DIR, train_models


MODEL_PATHS = {
    "category": DEFAULT_MODELS_DIR / "best_category_model.joblib",
    "priority": DEFAULT_MODELS_DIR / "best_priority_model.joblib",
}


def load_model_bundles(models_dir: str | Path = DEFAULT_MODELS_DIR) -> dict:
    """Load trained bundles, training them from the sample CSV if needed."""
    model_dir = Path(models_dir)
    paths = {
        task: model_dir / f"best_{task}_model.joblib"
        for task in ("category", "priority")
    }
    if not all(path.is_file() for path in paths.values()):
        train_models(models_dir=model_dir)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Model training did not create the required files: " + ", ".join(missing)
        )
    return {task: joblib.load(path) for task, path in paths.items()}


def predict_incident(description: str, models_dir: str | Path = DEFAULT_MODELS_DIR) -> dict:
    """Predict an incident category and priority from its text."""
    cleaned = clean_description(description)
    if not cleaned:
        raise ValueError("Enter an incident title or description to classify.")

    bundles = load_model_bundles(models_dir)
    predictions = {}
    for task, bundle in bundles.items():
        features = bundle["vectorizer"].transform([cleaned])
        classifier = bundle["model"]
        predictions[task] = str(classifier.predict(features)[0])
        if hasattr(classifier, "predict_proba"):
            probabilities = classifier.predict_proba(features)[0]
            predictions[f"{task}_confidence"] = float(max(probabilities))
        else:
            predictions[f"{task}_confidence"] = None
        predictions[f"{task}_model"] = bundle["algorithm"]
    return predictions
