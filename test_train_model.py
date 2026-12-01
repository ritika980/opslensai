import joblib
import pandas as pd

from src.train_model import predict_with_bundle, train_models


def test_training_compares_six_models_and_saves_loadable_winners(tmp_path):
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
    models_dir = tmp_path / "models"

    results = train_models(
        csv_path=csv_path,
        models_dir=models_dir,
        test_size=0.25,
        random_state=7,
    )

    assert len(results) == 6
    assert results["selected"].sum() == 2
    assert results["accuracy"].between(0, 1).all()
    assert results["weighted_f1"].between(0, 1).all()

    expected_labels = {
        "category": {"Network", "Database"},
        "priority": {"P1", "P2"},
    }
    for task_name in ("category", "priority"):
        model_path = models_dir / f"best_{task_name}_model.joblib"
        bundle = joblib.load(model_path)
        selected_algorithm = results.loc[
            (results["task"] == task_name) & results["selected"],
            "algorithm",
        ].iloc[0]

        assert bundle["task"] == task_name
        assert bundle["algorithm"] == selected_algorithm
        assert (
            predict_with_bundle(bundle, "API gateway packet loss")
            in expected_labels[task_name]
        )
