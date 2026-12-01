"""Compare incident classifiers and save detailed evaluation results."""

import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import DEFAULT_DATA_PATH, load_incidents, split_and_vectorize


DEFAULT_RESULTS_DIR = (
    Path(__file__).resolve().parents[1] / "models" / "evaluation"
)
IMPROVED_TFIDF_OPTIONS = {
    "max_features": 10000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "stop_words": "english",
    "sublinear_tf": True,
}


def _create_classifiers(version: str, random_state: int) -> dict:
    if version == "version_3_alternative":
        return {
            "Logistic Regression": LogisticRegression(
                C=2.0,
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=random_state,
            ),
            "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        }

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


def _save_confusion_heatmap(
    matrix,
    labels: list[str],
    title: str,
    output_path: Path,
) -> None:
    figure_width = max(6, len(labels) * 1.2)
    figure, axis = plt.subplots(figsize=(figure_width, figure_width * 0.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=axis,
    )
    axis.set_title(title)
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("Actual label")
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def evaluate_models(
    csv_path: str | Path = DEFAULT_DATA_PATH,
    results_dir: str | Path = DEFAULT_RESULTS_DIR,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Evaluate every algorithm/version on both targets and save the results."""
    incidents = load_incidents(csv_path)
    split = split_and_vectorize(
        incidents,
        test_size=test_size,
        random_state=random_state,
    )
    targets = {
        "category": (split.y_category_train, split.y_category_test),
        "priority": (split.y_priority_train, split.y_priority_test),
    }
    improved_vectorizer = TfidfVectorizer(**IMPROVED_TFIDF_OPTIONS)
    improved_features = (
        improved_vectorizer.fit_transform(split.train_text),
        improved_vectorizer.transform(split.test_text),
    )
    versions = (
        (
            "version_1_baseline",
            "Version 1: Baseline",
            (split.X_train, split.X_test),
        ),
        (
            "version_2_improved_tfidf",
            "Version 2: Improved preprocessing + TF-IDF",
            improved_features,
        ),
        (
            "version_3_alternative",
            "Version 3: Alternative classifier settings",
            improved_features,
        ),
    )

    output_dir = Path(results_dir)
    plot_dir = output_dir / "confusion_matrices"
    plot_dir.mkdir(parents=True, exist_ok=True)

    metric_rows = []
    confusion_rows = []
    reports = {}
    for version_key, version_name, (X_train, X_test) in versions:
        for task_name, (y_train, y_test) in targets.items():
            labels = sorted(y_train.unique())
            for algorithm_name, classifier in _create_classifiers(
                version_key,
                random_state,
            ).items():
                classifier.fit(X_train, y_train)
                predictions = classifier.predict(X_test)
                matrix = confusion_matrix(y_test, predictions, labels=labels)

                metric_rows.append(
                    {
                        "version": version_name,
                        "task": task_name,
                        "algorithm": algorithm_name,
                        "accuracy": accuracy_score(y_test, predictions),
                        "precision_macro": precision_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        ),
                        "recall_macro": recall_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        ),
                        "f1_macro": f1_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="macro",
                            zero_division=0,
                        ),
                        "precision_weighted": precision_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="weighted",
                            zero_division=0,
                        ),
                        "recall_weighted": recall_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="weighted",
                            zero_division=0,
                        ),
                        "f1_weighted": f1_score(
                            y_test,
                            predictions,
                            labels=labels,
                            average="weighted",
                            zero_division=0,
                        ),
                        "selected": False,
                    }
                )

                report_key = f"{version_key}|{task_name}|{algorithm_name}"
                reports[report_key] = classification_report(
                    y_test,
                    predictions,
                    labels=labels,
                    target_names=[str(label) for label in labels],
                    output_dict=True,
                    zero_division=0,
                )
                for actual_index, actual_label in enumerate(labels):
                    for predicted_index, predicted_label in enumerate(labels):
                        confusion_rows.append(
                            {
                                "version": version_name,
                                "task": task_name,
                                "algorithm": algorithm_name,
                                "actual_label": actual_label,
                                "predicted_label": predicted_label,
                                "count": int(matrix[actual_index, predicted_index]),
                            }
                        )

                filename = re.sub(
                    r"[^a-z0-9]+",
                    "_",
                    f"{version_key}_{task_name}_{algorithm_name}".lower(),
                ).strip("_")
                _save_confusion_heatmap(
                    matrix,
                    [str(label) for label in labels],
                    f"{version_name} - {task_name.title()} - {algorithm_name}",
                    plot_dir / f"{filename}.png",
                )

    comparison = pd.DataFrame(metric_rows)
    for _, task_rows in comparison.groupby(["version", "task"], sort=False):
        best_index = task_rows.sort_values(
            ["accuracy", "f1_weighted"],
            ascending=False,
            kind="stable",
        ).index[0]
        comparison.loc[best_index, "selected"] = True

    comparison_path = output_dir / "model_comparison.csv"
    confusion_path = output_dir / "confusion_matrices.csv"
    reports_path = output_dir / "classification_reports.json"
    comparison.to_csv(comparison_path, index=False)
    pd.DataFrame(confusion_rows).to_csv(confusion_path, index=False)
    with reports_path.open("w", encoding="utf-8") as report_file:
        json.dump(reports, report_file, indent=2)

    print("Model comparison (held-out test data):")
    print(comparison.to_string(index=False, float_format=lambda score: f"{score:.3f}"))
    print(f"\nComparison table: {comparison_path}")
    print(f"Classification reports: {reports_path}")
    print(f"Confusion matrix values: {confusion_path}")
    print(f"Confusion matrix heatmaps: {plot_dir}")
    return comparison


if __name__ == "__main__":
    evaluate_models()
