import pandas as pd

from src.database import (
    create_incident,
    delete_incident,
    initialize_database,
    list_incidents,
    update_incident_status,
)


def test_database_seeds_sample_data_and_supports_incident_management(tmp_path):
    database_path = tmp_path / "database" / "incidents.db"
    csv_path = tmp_path / "incidents.csv"
    pd.DataFrame(
        [
            {
                "incident_id": "SAMPLE-1",
                "description": "API gateway unavailable",
                "category": "Network",
                "priority": "P1",
                "status": "Open",
                "created_at": "2025-01-01T10:00:00",
            }
        ]
    ).to_csv(csv_path, index=False)

    initialize_database(database_path, csv_path)
    sample = list_incidents(database_path=database_path)
    assert len(sample) == 1
    assert sample.loc[0, "reported_by"] == "Sample data"

    incident_id = create_incident(
        {
            "title": "Login unavailable",
            "description": "Users cannot sign in",
            "reported_by": "Operator",
            "affected_system": "Identity service",
            "additional_details": "",
            "category": "Auth",
            "priority": "P2",
        },
        database_path=database_path,
    )
    filtered = list_incidents(
        search="Identity",
        category="Auth",
        priority="P2",
        status="Open",
        database_path=database_path,
    )
    assert filtered["incident_id"].tolist() == [incident_id]

    update_incident_status(incident_id, "Resolved", database_path)
    assert (
        list_incidents(search=incident_id, database_path=database_path)
        .iloc[0]["status"]
        == "Resolved"
    )
    delete_incident(incident_id, database_path)
    assert list_incidents(search=incident_id, database_path=database_path).empty


def test_database_rejects_unknown_status_and_missing_incidents(tmp_path):
    database_path = tmp_path / "incidents.db"
    csv_path = tmp_path / "incidents.csv"
    pd.DataFrame(
        columns=["incident_id", "description", "category", "priority", "status", "created_at"]
    ).to_csv(csv_path, index=False)
    initialize_database(database_path, csv_path)

    try:
        update_incident_status("missing", "Invalid", database_path)
    except ValueError as error:
        assert "Status must be one of" in str(error)
    else:
        raise AssertionError("Invalid status should be rejected.")

    try:
        delete_incident("missing", database_path)
    except ValueError as error:
        assert "was not found" in str(error)
    else:
        raise AssertionError("Deleting a missing incident should be rejected.")
