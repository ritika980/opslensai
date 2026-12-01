"""Optional OpenAI-compatible LLM incident analysis."""

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from dotenv import load_dotenv


class LLMUnavailableError(RuntimeError):
    """Raised when an LLM summary cannot be requested."""


def generate_incident_summary(incident: dict[str, str]) -> str:
    """Request a cautious root-cause analysis using an OpenAI-compatible API."""
    load_dotenv()
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        raise LLMUnavailableError(
            "AI analysis is not configured. Add LLM_API_KEY to your local .env file "
            "and restart the app. All non-AI features remain available."
        )

    base_url = os.getenv(
        "LLM_BASE_URL",
        "https://api.openai.com/v1/chat/completions",
    ).strip()
    model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    incident_context = "\n".join(
        f"{label}: {incident.get(key, '')}"
        for key, label in (
            ("title", "Title"),
            ("description", "Description"),
            ("category", "Predicted category"),
            ("priority", "Predicted priority"),
            ("affected_system", "Affected system"),
            ("additional_details", "Additional details"),
        )
    )
    body = {
        "model": model,
        "temperature": 0.2,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a cautious IT incident triage assistant. Do not claim "
                    "a root cause is confirmed. Clearly distinguish hypotheses from "
                    "facts, and provide safe, ordered troubleshooting and next steps. "
                    "Use concise headings: Summary, Possible root cause, "
                    "Troubleshooting steps, Recommended next actions."
                ),
            },
            {"role": "user", "content": incident_context},
        ],
    }
    request = Request(
        base_url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise LLMUnavailableError(
            f"The AI provider returned HTTP {error.code}. Check the API key, model, "
            "and provider settings, then try again."
        ) from error
    except (URLError, TimeoutError) as error:
        raise LLMUnavailableError(
            "The AI provider could not be reached. Check your connection and try again."
        ) from error
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        raise LLMUnavailableError(
            "The AI provider returned an unexpected response. Try again later."
        ) from error

    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMUnavailableError(
            "The AI provider returned an unexpected response. Try again later."
        ) from error
    if not isinstance(content, str) or not content.strip():
        raise LLMUnavailableError(
            "The AI provider returned an empty analysis. Try again later."
        )
    return content.strip()
