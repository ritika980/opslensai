"""Train and compare incident category and priority classifiers."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import (
    DEFAULT_DATA_PATH,
    clean_description,
    load_incidents,
    split_and_vectorize,
)


DEFAULT_MODELS_DIR = Path(__file__).resolve().parents[1] / "models"


def train_models(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    models_dir: str | Path = DEFAULT_MODELS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Train six classifiers, compare held-out scores, and save both winners."""
    incidents = load_incidents(csv_path)
    split = split_and_vectorize(
        incidents,
        test_size=test_size,
        random_state=random_state,
    )
    targets = {
        "category": (
            split.y_category_train,
            split.y_category_test,
        ),
        "priority": (
            split.y_priority_train,
            split.y_priority_test,
        ),
    }

    def create_classifiers():
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
            ),
            "Multinomial Naive Bayes": MultinomialNB(),
        }

    output_dir = Path(models_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    selected_models = {}
    for task_name, (y_train, y_test) in targets.items():
        task_candidates = []
        for algorithm_name, classifier in create_classifiers().items():
            classifier.fit(split.X_train, y_train)
            predictions = classifier.predict(split.X_test)
            candidate = {
                "task": task_name,
                "algorithm": algorithm_name,
                "accuracy": accuracy_score(y_test, predictions),
                "weighted_f1": f1_score(
                    y_test,
                    predictions,
                    average="weighted",
                    zero_division=0,
                ),
                "classifier": classifier,
            }
            task_candidates.append(candidate)

        winner = max(
            task_candidates,
            key=lambda result: (result["accuracy"], result["weighted_f1"]),
        )
        model_path = output_dir / f"best_{task_name}_model.joblib"
        joblib.dump(
            {
                "task": task_name,
                "algorithm": winner["algorithm"],
                "model": winner["classifier"],
                "vectorizer": split.vectorizer,
            },
            model_path,
        )
        selected_models[task_name] = (winner["algorithm"], model_path)

        for candidate in task_candidates:
            results.append(
                {
                    "task": candidate["task"],
                    "algorithm": candidate["algorithm"],
                    "accuracy": candidate["accuracy"],
                    "weighted_f1": candidate["weighted_f1"],
                    "selected": candidate is winner,
                }
            )

    results_frame = pd.DataFrame(results)
    print("Held-out model comparison:")
    print(results_frame.to_string(index=False, float_format=lambda score: f"{score:.3f}"))
    print("\nSelected models:")
    for task_name, (algorithm_name, model_path) in selected_models.items():
        print(f"{task_name.title()}: {algorithm_name} -> {model_path}")

    return results_frame


def predict_with_bundle(bundle: dict, description: str) -> str:
    """Use a saved model bundle to predict one cleaned incident description."""
    features = bundle["vectorizer"].transform([clean_description(description)])
    return str(bundle["model"].predict(features)[0])


if __name__ == "__main__":
    train_models()
