import json

import pandas as pd

from src.evaluation import evaluate_models


def test_evaluation_saves_real_metrics_reports_and_heatmaps(tmp_path):
    rows = []
    for category in ("Network", "Database"):
        for priority in ("P1", "P2"):
            for index in range(8):
                rows.append(
                    {
                        "incident_id": f"INC-{len(rows) + 1:03d}",
                        "description": (
                            f"{category.lower()} {priority.lower()} "
                            f"sampleword{index:02d}"
                        ),
                        "category": category,
                        "priority": priority,
                    }
                )
    csv_path = tmp_path / "incidents.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    results_dir = tmp_path / "evaluation"

    comparison = evaluate_models(
        csv_path=csv_path,
        results_dir=results_dir,
        test_size=0.25,
        random_state=7,
    )

    assert len(comparison) == 18
    assert comparison.groupby(["version", "task"]).size().eq(3).all()
    assert comparison.groupby(["version", "task"])["selected"].sum().eq(1).all()
    for metric in (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ):
        assert comparison[metric].between(0, 1).all()

    assert (results_dir / "model_comparison.csv").is_file()
    assert (results_dir / "confusion_matrices.csv").is_file()
    reports_path = results_dir / "classification_reports.json"
    with reports_path.open(encoding="utf-8") as report_file:
        reports = json.load(report_file)
    assert len(reports) == 18
    assert len(list((results_dir / "confusion_matrices").glob("*.png"))) == 18
