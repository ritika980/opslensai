import pytest

from src.llm_summary import LLMUnavailableError, generate_incident_summary


def test_llm_summary_explains_missing_api_key(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "")

    with pytest.raises(LLMUnavailableError, match="All non-AI features remain available"):
        generate_incident_summary({"title": "API unavailable"})
