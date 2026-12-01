import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing import (
    clean_description,
    load_incidents,
    split_and_vectorize,
)


def test_clean_description_lowercases_and_normalizes_spacing():
    assert clean_description("  API!!!   Gateway\tFAILED... ") == "api gateway failed"
    assert clean_description(None) == ""


def test_load_incidents_cleans_text_and_drops_unusable_and_duplicate_rows(tmp_path):
    source = pd.DataFrame(
        [
            {
                "incident_id": "INC-1",
                "description": " API!!! unavailable ",
                "category": " Network ",
                "priority": " P1 ",
                "status": None,
            },
            {
                "incident_id": "INC-1",
                "description": " API!!! unavailable ",
                "category": " Network ",
                "priority": " P1 ",
                "status": None,
            },
            {
                "incident_id": "INC-2",
                "description": None,
                "category": "Network",
                "priority": "P2",
            },
            {
                "incident_id": "INC-3",
                "description": "database timeout",
                "category": None,
                "priority": "P1",
            },
        ]
    )
    csv_path = tmp_path / "incidents.csv"
    source.to_csv(csv_path, index=False)

    cleaned = load_incidents(csv_path)

    assert len(cleaned) == 1
    assert cleaned.loc[0, "description"] == "api unavailable"
    assert cleaned.loc[0, "category"] == "Network"
    assert cleaned.loc[0, "priority"] == "P1"
    assert cleaned.loc[0, "status"] == "Unknown"


def test_split_fits_tfidf_on_training_text_and_returns_both_targets():
    rows = []
    for category in ("Network", "Database"):
        for priority in ("P1", "P2"):
            for _ in range(4):
                index = len(rows)
                rows.append(
                    {
                        "description": f"shared markerword{index:03d}",
                        "category": category,
                        "priority": priority,
                    }
                )

    incidents = pd.DataFrame(rows)
    strata = pd.factorize(
        incidents[["category", "priority"]].astype(str).agg("|".join, axis=1)
    )[0]
    _, test_indices = train_test_split(
        range(len(incidents)),
        test_size=0.25,
        random_state=7,
        stratify=strata,
    )
    split = split_and_vectorize(incidents, test_size=0.25, random_state=7)
    test_only_tokens = {
        rows[index]["description"].split()[1] for index in test_indices
    }

    assert split.X_train.shape[0] == len(split.y_category_train) == 12
    assert split.X_test.shape[0] == len(split.y_category_test) == 4
    assert len(split.y_priority_train) == 12
    assert len(split.y_priority_test) == 4
    assert split.X_train.shape[1] == split.X_test.shape[1]
    assert set(split.y_category_train) == {"Network", "Database"}
    assert set(split.y_priority_train) == {"P1", "P2"}
    assert test_only_tokens.isdisjoint(split.vectorizer.vocabulary_)
