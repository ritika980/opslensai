"""Streamlit interface for the OpsLens AI incident management system."""

from datetime import datetime, time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.database import (
    DEFAULT_DATABASE_PATH,
    INCIDENT_STATUSES,
    create_incident,
    delete_incident,
    initialize_database,
    list_incidents,
    update_incident_status,
)
from src.evaluation import evaluate_models
from src.llm_summary import LLMUnavailableError, generate_incident_summary
from src.prediction import predict_incident


INCIDENT_CATEGORIES = ("Network", "Database", "Auth", "UI")
PRIORITY_LEVELS = ("P1", "P2", "P3", "P4")
EVALUATION_DIR = Path(__file__).resolve().parent / "models" / "evaluation"

st.set_page_config(
    page_title="OpsLens AI",
    page_icon="O",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f3f6fb; }
    [data-testid="stSidebar"] {
        background: #101c35;
        border-right: 1px solid #22314f;
    }
    [data-testid="stSidebar"] * { color: #e7eefb; }
    [data-testid="stSidebar"] [data-baseweb="radio"] div[role="radio"] {
        color: #e7eefb;
    }
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e1e8f2;
        border-radius: 14px;
        padding: 18px 20px;
        box-shadow: 0 3px 12px rgba(24, 39, 75, 0.05);
    }
    [data-testid="stMetricLabel"] { color: #64748b; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #172554; font-weight: 700; }
    div.stButton > button[kind="primary"] {
        background: #2563eb;
        border-color: #2563eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _format_confidence(value: float | None) -> str:
    return "Not available" if value is None else f"{value:.0%}"


def render_dashboard() -> None:
    incidents = list_incidents()
    st.title("OpsLens AI")
    st.caption("Intelligent Incident Detection, Prediction & Analysis.")
    if incidents.empty:
        st.info("No incidents are available yet. Report the first incident to get started.")
        return

    active_count = int(incidents["status"].isin(("Open", "In Progress")).sum())
    resolved_count = int(incidents["status"].isin(("Resolved", "Closed")).sum())
    critical_count = int(incidents["priority"].eq("P1").sum())
    metrics = (
        ("Total incidents", len(incidents)),
        ("Open incidents", active_count),
        ("Resolved incidents", resolved_count),
        ("Critical incidents", critical_count),
    )
    columns = st.columns(len(metrics))
    for column, (label, value) in zip(columns, metrics):
        column.metric(label, f"{value:,}")

    charts = st.columns(2)
    with charts[0]:
        st.subheader("Incidents by category")
        counts = incidents["category"].value_counts().reindex(
            INCIDENT_CATEGORIES, fill_value=0
        )
        st.bar_chart(counts.rename("Incidents"), color="#2563eb")
    with charts[1]:
        st.subheader("Incidents by priority")
        counts = incidents["priority"].value_counts().reindex(
            PRIORITY_LEVELS, fill_value=0
        )
        st.bar_chart(counts.rename("Incidents"), color="#f97316")

    st.subheader("Recent incident reports")
    recent = incidents.head(8)
    st.dataframe(
        recent[
            [
                "incident_id",
                "title",
                "category",
                "priority",
                "status",
                "affected_system",
                "created_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_incident_report() -> None:
    st.title("Report an incident")
    st.caption("Submit a technical issue for automatic category and priority triage.")
    with st.form("incident_report_form", clear_on_submit=True):
        title = st.text_input("Incident title", max_chars=120)
        description = st.text_area(
            "Incident description",
            placeholder="Describe the symptoms, impact, and when they started.",
            height=130,
        )
        first_row = st.columns(2)
        reported_by = first_row[0].text_input("Reported by")
        affected_system = first_row[1].text_input("Affected system")
        second_row = st.columns(2)
        incident_date = second_row[0].date_input("Date")
        incident_time = second_row[1].time_input("Time", value=time(datetime.now().hour, 0))
        additional_details = st.text_area(
            "Additional details (optional)",
            placeholder="Recent changes, error messages, or troubleshooting already tried.",
        )
        submitted = st.form_submit_button(
            "Submit incident",
            type="primary",
            use_container_width=True,
        )

    if not submitted:
        return
    missing = [
        label
        for label, value in (
            ("incident title", title),
            ("incident description", description),
            ("reported by", reported_by),
            ("affected system", affected_system),
        )
        if not value.strip()
    ]
    if missing:
        st.error("Please complete: " + ", ".join(missing) + ".")
        return

    try:
        model_text = " ".join(
            (title, description, affected_system, additional_details)
        )
        prediction = predict_incident(model_text)
        incident_id = create_incident(
            {
                "title": title,
                "description": description,
                "reported_by": reported_by,
                "affected_system": affected_system,
                "additional_details": additional_details,
                "category": prediction["category"],
                "priority": prediction["priority"],
                "created_at": datetime.combine(
                    incident_date,
                    incident_time,
                ).isoformat(timespec="minutes"),
            }
        )
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"The incident could not be submitted: {error}")
        return

    st.success(f"Incident {incident_id} was submitted successfully.")
    result_columns = st.columns(4)
    result_columns[0].metric("Predicted category", prediction["category"])
    result_columns[1].metric("Predicted priority", prediction["priority"])
    result_columns[2].metric(
        "Category confidence",
        _format_confidence(prediction["category_confidence"]),
    )
    result_columns[3].metric(
        "Priority confidence",
        _format_confidence(prediction["priority_confidence"]),
    )
    st.caption(
        "Predictions are model estimates from the supplied synthetic training data; "
        "review them before using them for operational decisions."
    )


def render_incident_management() -> None:
    st.title("Incident management")
    filters = st.columns(4)
    search = filters[0].text_input("Search", placeholder="ID, title, system, reporter")
    category = filters[1].selectbox("Category", ("All",) + INCIDENT_CATEGORIES)
    priority = filters[2].selectbox("Priority", ("All",) + PRIORITY_LEVELS)
    status = filters[3].selectbox("Status", ("All",) + INCIDENT_STATUSES)

    incidents = list_incidents(
        search=search,
        category=category,
        priority=priority,
        status=status,
    )
    st.caption(f"{len(incidents):,} matching incidents")
    if incidents.empty:
        st.info("No incidents match those filters.")
        return

    st.dataframe(
        incidents[
            [
                "incident_id",
                "title",
                "category",
                "priority",
                "status",
                "reported_by",
                "affected_system",
                "created_at",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )

    options = {
        f"{row.incident_id} · {row.title}": row.incident_id
        for row in incidents.itertuples(index=False)
    }
    selected_label = st.selectbox("Select incident to manage", list(options))
    selected_id = options[selected_label]
    selected_incident = incidents.loc[
        incidents["incident_id"].eq(selected_id)
    ].iloc[0]
    with st.expander("View incident details"):
        st.write(f"**Description:** {selected_incident['description']}")
        st.write(f"**Additional details:** {selected_incident['additional_details']}")

    action_columns = st.columns([2, 1, 1])
    new_status = action_columns[0].selectbox(
        "Update status",
        INCIDENT_STATUSES,
        index=INCIDENT_STATUSES.index(selected_incident["status"])
        if selected_incident["status"] in INCIDENT_STATUSES
        else 0,
        key=f"status_{selected_id}",
    )
    if action_columns[1].button("Save status", use_container_width=True):
        try:
            update_incident_status(selected_id, new_status)
        except ValueError as error:
            st.error(str(error))
        else:
            st.success("Incident status updated.")
            st.rerun()

    confirm_delete = action_columns[2].checkbox(
        "Confirm delete",
        key=f"confirm_delete_{selected_id}",
    )
    if action_columns[2].button(
        "Delete incident",
        disabled=not confirm_delete,
        use_container_width=True,
    ):
        try:
            delete_incident(selected_id)
        except ValueError as error:
            st.error(str(error))
        else:
            st.success("Incident deleted.")
            st.rerun()


def render_model_performance() -> None:
    st.title("ML model performance")
    st.caption(
        "Metrics are calculated from held-out predictions on the synthetic sample "
        "dataset. They are not hard-coded or production benchmarks."
    )
    if not st.button("Train and evaluate models", type="primary"):
        st.info(
            "Run evaluation to compare Logistic Regression, Random Forest, and "
            "Multinomial Naive Bayes for category and priority classification."
        )
        return

    try:
        with st.spinner("Training models and evaluating held-out predictions..."):
            comparison = evaluate_models()
    except (ValueError, OSError, RuntimeError) as error:
        st.error(f"Model evaluation failed: {error}")
        return

    metrics = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ]
    st.subheader("Model comparison")
    st.dataframe(
        comparison[
            ["task", "version", "algorithm", *metrics, "selected"]
        ].sort_values(["task", "version", "algorithm"]),
        use_container_width=True,
        hide_index=True,
    )
    selected_task = st.selectbox("Confusion matrix task", ("category", "priority"))
    selected_version = st.selectbox(
        "Evaluation version",
        comparison["version"].drop_duplicates().tolist(),
    )
    selected_algorithm = st.selectbox(
        "Model",
        comparison.loc[
            comparison["task"].eq(selected_task), "algorithm"
        ].drop_duplicates().tolist(),
    )
    confusion_path = EVALUATION_DIR / "confusion_matrices.csv"
    if confusion_path.is_file():
        confusion = pd.read_csv(confusion_path)
        selected = confusion.loc[
            confusion["task"].eq(selected_task)
            & confusion["version"].eq(selected_version)
            & confusion["algorithm"].eq(selected_algorithm)
        ]
        if not selected.empty:
            matrix = selected.pivot(
                index="actual_label",
                columns="predicted_label",
                values="count",
            ).fillna(0).astype(int)
            st.subheader("Confusion matrix")
            st.caption("Rows are actual labels; columns are predicted labels.")
            st.dataframe(matrix, use_container_width=True)


def render_ai_analysis() -> None:
    st.title("AI root-cause analysis")
    st.caption(
        "Optional LLM assistance. Incident details are sent to the configured "
        "provider only when you request an analysis."
    )
    incidents = list_incidents()
    if incidents.empty:
        st.info("Report an incident before requesting an analysis.")
        return
    options = {
        f"{row.incident_id} · {row.title}": row.incident_id
        for row in incidents.itertuples(index=False)
    }
    selected_id = options[
        st.selectbox("Choose an incident", list(options), key="analysis_incident")
    ]
    incident = incidents.loc[incidents["incident_id"].eq(selected_id)].iloc[0]
    st.write(f"**Predicted category:** {incident['category']}")
    st.write(f"**Predicted priority:** {incident['priority']}")
    if st.button("Generate AI analysis", type="primary"):
        try:
            with st.spinner("Requesting incident analysis..."):
                analysis = generate_incident_summary(incident.to_dict())
        except LLMUnavailableError as error:
            st.warning(str(error))
        else:
            st.session_state["analysis_result"] = (selected_id, analysis)
    stored_result = st.session_state.get("analysis_result")
    if stored_result and stored_result[0] == selected_id:
        st.markdown(stored_result[1])


def main() -> None:
    try:
        initialize_database()
    except (OSError, ValueError) as error:
        st.error(f"Could not initialize the incident database: {error}")
        st.stop()

    with st.sidebar:
        st.title("OpsLens AI")
        st.caption("Incident intelligence workspace")
        st.divider()
        page = st.radio(
            "Navigation",
            (
                "Dashboard",
                "Report incident",
                "Manage incidents",
                "ML performance",
                "AI analysis",
            ),
            label_visibility="collapsed",
        )
        st.divider()
        st.caption("Local database · " + DEFAULT_DATABASE_PATH.name)

    renderers = {
        "Dashboard": render_dashboard,
        "Report incident": render_incident_report,
        "Manage incidents": render_incident_management,
        "ML performance": render_model_performance,
        "AI analysis": render_ai_analysis,
    }
    renderers[page]()


if __name__ == "__main__":
    main()
