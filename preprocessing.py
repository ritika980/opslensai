"""Helpers for preparing incident text and targets for machine learning."""

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = ("description", "category", "priority")
DEFAULT_DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "incidents.csv"


@dataclass(frozen=True)
class IncidentDataSplit:
    """Split descriptions, vectorized features, targets, and fitted vectorizer."""

    train_text: pd.Series
    test_text: pd.Series
    X_train: sparse.csr_matrix
    X_test: sparse.csr_matrix
    y_category_train: pd.Series
    y_category_test: pd.Series
    y_priority_train: pd.Series
    y_priority_test: pd.Series
    vectorizer: TfidfVectorizer


def clean_description(value: object) -> str:
    """Lowercase a description and replace punctuation with single spaces."""
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clean_incidents(incidents: pd.DataFrame) -> pd.DataFrame:
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(incidents.columns))
    if missing_columns:
        raise ValueError(
            "Incident data is missing required columns: "
            + ", ".join(missing_columns)
        )

    cleaned = incidents.copy()
    cleaned["description"] = cleaned["description"].map(clean_description)
    cleaned["category"] = cleaned["category"].fillna("").astype(str).str.strip()
    cleaned["priority"] = cleaned["priority"].fillna("").astype(str).str.strip()

    has_required_values = (
        cleaned["description"].ne("")
        & cleaned["category"].ne("")
        & cleaned["priority"].ne("")
    )
    cleaned = cleaned.loc[has_required_values].copy()
    optional_columns = [
        column for column in cleaned.columns if column not in REQUIRED_COLUMNS
    ]
    cleaned[optional_columns] = (
        cleaned[optional_columns].astype("object").fillna("Unknown")
    )
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def load_incidents(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Read the incident CSV, clean its text, and discard unusable duplicates."""
    incidents = pd.read_csv(csv_path)
    return _clean_incidents(incidents)


def split_and_vectorize(
    incidents: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int | None = 5000,
) -> IncidentDataSplit:
    """Split incidents, then fit TF-IDF only on training descriptions."""
    cleaned = _clean_incidents(incidents)
    if len(cleaned) < 2:
        raise ValueError("At least two usable incidents are required to split the data.")

    # Stratifying by both labels helps preserve their combinations in each split.
    strata = pd.factorize(
        cleaned[["category", "priority"]].astype(str).agg("|".join, axis=1)
    )[0]
    train_indices, test_indices = train_test_split(
        range(len(cleaned)),
        test_size=test_size,
        random_state=random_state,
        stratify=strata,
    )

    train_text = cleaned.iloc[train_indices]["description"]
    test_text = cleaned.iloc[test_indices]["description"]
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    return IncidentDataSplit(
        train_text=train_text.reset_index(drop=True),
        test_text=test_text.reset_index(drop=True),
        X_train=X_train,
        X_test=X_test,
        y_category_train=cleaned.iloc[train_indices]["category"].reset_index(drop=True),
        y_category_test=cleaned.iloc[test_indices]["category"].reset_index(drop=True),
        y_priority_train=cleaned.iloc[train_indices]["priority"].reset_index(drop=True),
        y_priority_test=cleaned.iloc[test_indices]["priority"].reset_index(drop=True),
        vectorizer=vectorizer,
    )
