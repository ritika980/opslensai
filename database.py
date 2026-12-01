"""SQLite persistence helpers for reported incidents."""

from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import uuid

import pandas as pd

from src.preprocessing import DEFAULT_DATA_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_PATH = PROJECT_ROOT / "database" / "incidents.db"
INCIDENT_STATUSES = ("Open", "In Progress", "Resolved", "Closed")


@contextmanager
def _connect(database_path: str | Path = DEFAULT_DATABASE_PATH):
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database(
    database_path: str | Path = DEFAULT_DATABASE_PATH,
    csv_path: str | Path = DEFAULT_DATA_PATH,
) -> None:
    """Create the incident table and seed it once from the sample CSV."""
    with _connect(database_path) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS incidents (
                incident_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                reported_by TEXT NOT NULL,
                affected_system TEXT NOT NULL,
                additional_details TEXT NOT NULL DEFAULT '',
                category TEXT NOT NULL,
                priority TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_incidents_created_at "
            "ON incidents(created_at)"
        )
        existing_count = connection.execute(
            "SELECT COUNT(*) FROM incidents"
        ).fetchone()[0]
        if existing_count == 0:
            sample_rows = pd.read_csv(csv_path).fillna("")
            for row in sample_rows.to_dict(orient="records"):
                description = str(row.get("description", "")).strip()
                if not description:
                    continue
                incident_id = str(row.get("incident_id") or uuid.uuid4().hex)
                title = description.split(".")[0].strip().capitalize()[:120]
                status = str(row.get("status", "Open")).strip() or "Open"
                if status not in INCIDENT_STATUSES:
                    status = "Open"
                connection.execute(
                    """
                    INSERT OR IGNORE INTO incidents (
                        incident_id, title, description, reported_by,
                        affected_system, additional_details, category,
                        priority, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        incident_id,
                        title or "Historical incident",
                        description,
                        "Sample data",
                        "Not specified",
                        "Synthetic historical training record.",
                        str(row.get("category", "Unknown")),
                        str(row.get("priority", "P4")),
                        status,
                        str(row.get("created_at") or datetime.now(timezone.utc).isoformat()),
                    ),
                )


def create_incident(
    incident: dict[str, str],
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> str:
    """Persist a validated incident and return its generated incident ID."""
    incident_id = f"INC-{uuid.uuid4().hex[:8].upper()}"
    created_at = incident.get("created_at") or datetime.now(timezone.utc).isoformat()
    with _connect(database_path) as connection:
        connection.execute(
            """
            INSERT INTO incidents (
                incident_id, title, description, reported_by, affected_system,
                additional_details, category, priority, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                incident_id,
                incident["title"].strip(),
                incident["description"].strip(),
                incident["reported_by"].strip(),
                incident["affected_system"].strip(),
                incident.get("additional_details", "").strip(),
                incident["category"],
                incident["priority"],
                "Open",
                created_at,
            ),
        )
    return incident_id


def list_incidents(
    search: str = "",
    category: str | None = None,
    priority: str | None = None,
    status: str | None = None,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> pd.DataFrame:
    """Return incidents matching optional search and classification filters."""
    clauses = []
    parameters: list[str] = []
    if search.strip():
        pattern = f"%{search.strip()}%"
        clauses.append(
            "(incident_id LIKE ? OR title LIKE ? OR description LIKE ? "
            "OR reported_by LIKE ? OR affected_system LIKE ?)"
        )
        parameters.extend([pattern] * 5)
    for column, value in (
        ("category", category),
        ("priority", priority),
        ("status", status),
    ):
        if value and value != "All":
            clauses.append(f"{column} = ?")
            parameters.append(value)
    where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    query = (
        "SELECT incident_id, title, description, reported_by, affected_system, "
        "additional_details, category, priority, status, created_at "
        f"FROM incidents {where_clause} ORDER BY created_at DESC, incident_id DESC"
    )
    with _connect(database_path) as connection:
        rows = connection.execute(query, parameters).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


def update_incident_status(
    incident_id: str,
    status: str,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> None:
    """Update an incident status, rejecting unsupported status values."""
    if status not in INCIDENT_STATUSES:
        raise ValueError(f"Status must be one of: {', '.join(INCIDENT_STATUSES)}.")
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "UPDATE incidents SET status = ? WHERE incident_id = ?",
            (status, incident_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Incident {incident_id} was not found.")


def delete_incident(
    incident_id: str,
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> None:
    """Delete an incident by its identifier."""
    with _connect(database_path) as connection:
        cursor = connection.execute(
            "DELETE FROM incidents WHERE incident_id = ?",
            (incident_id,),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Incident {incident_id} was not found.")
