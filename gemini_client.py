# =====================================
# CICADA RESEARCH ENGINE
# GEMINI API CLIENT
# Version 1.0.0
# =====================================

import base64
import json
import os
import re
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).parent
ENV_PATH = PROJECT_ROOT / ".env"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
VERTEX_EXPRESS_BASE = "https://aiplatform.googleapis.com/v1/publishers/google/models"

AVAILABLE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-flash-latest",
    "gemini-pro-latest",
    "gemini-4-neon",
]

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class GeminiAPIError(RuntimeError):
    """Raised when a Gemini API request fails."""


def load_env():
    """Loads .env from the project directory if present."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)


def get_api_key(override_key=None):
    """Returns the active Gemini API key from override, environment, or .env."""
    if override_key and str(override_key).strip():
        return str(override_key).strip()
    load_env()
    return (
        os.environ.get("GEMINI_API_KEY")
        or os.environ.get("GOOGLE_API_KEY")
        or ""
    ).strip()


def get_default_model(override_model=None):
    """Returns the configured Gemini model name."""
    if override_model and str(override_model).strip():
        return str(override_model).strip()
    load_env()
    return os.environ.get("GEMINI_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def is_gemini_configured(override_key=None):
    """Returns True when a non-empty Gemini API key is available."""
    return bool(get_api_key(override_key))


def save_api_key_to_env(api_key, model=None):
    """Saves GEMINI_API_KEY (and optional GEMINI_MODEL) to the local .env file."""
    cleaned_key = str(api_key).strip()
    lines = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()

    def _upsert(entries, key_name, value):
        updated = False
        result = []
        for line in entries:
            if line.strip().startswith(f"{key_name}="):
                result.append(f"{key_name}={value}")
                updated = True
            else:
                result.append(line)
        if not updated:
            result.append(f"{key_name}={value}")
        return result

    lines = _upsert(lines, "GEMINI_API_KEY", cleaned_key)
    os.environ["GEMINI_API_KEY"] = cleaned_key

    if model and str(model).strip():
        cleaned_model = str(model).strip()
        lines = _upsert(lines, "GEMINI_MODEL", cleaned_model)
        os.environ["GEMINI_MODEL"] = cleaned_model

    ENV_PATH.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")


def _extract_response_text(payload):
    candidates = payload.get("candidates") or []
    if not candidates:
        feedback = payload.get("promptFeedback")
        raise GeminiAPIError(
            f"Gemini returned no candidates. Prompt feedback: {feedback}"
        )
    parts = candidates[0].get("content", {}).get("parts", [])
    texts = [part.get("text", "") for part in parts if "text" in part]
    combined = "\n".join(t for t in texts if t).strip()
    if not combined:
        finish_reason = candidates[0].get("finishReason", "UNKNOWN")
        raise GeminiAPIError(
            f"Gemini returned empty text (finishReason={finish_reason})."
        )
    return combined


def parse_json_response(raw_text):
    """Extracts and parses a JSON object from a Gemini response string."""
    cleaned = raw_text.strip()
    # Strip optional markdown code fences
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: locate outermost JSON object braces
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError:
                pass
    return None


FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-3.5-flash",
]


def _post_generate_content(resolved_key, resolved_model, body, timeout):
    """
    Posts to Gemini Developer API using the modern `x-goog-api-key` header
    (compatible with both new `AQ.` keys and legacy `AIza...` keys).
    Includes automatic retry on transient HTTP 503/timeouts and fallback
    to healthy Flash-Lite models during temporary demand spikes.
    """
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": resolved_key,
    }

    models_to_try = [resolved_model] + [
        m for m in FALLBACK_MODELS if m != resolved_model
    ]

    last_error = None

    for model_idx, candidate_model in enumerate(models_to_try):
        primary_url = f"{GEMINI_API_BASE}/{candidate_model}:generateContent"
        attempts = 2 if model_idx == 0 else 1

        for attempt in range(attempts):
            try:
                response = requests.post(
                    primary_url,
                    headers=headers,
                    json=body,
                    timeout=timeout,
                )
            except requests.RequestException as exc:
                last_error = f"Network error contacting Gemini API ({candidate_model}): {exc}"
                if attempt + 1 < attempts:
                    time.sleep(1.5)
                    continue
                break

            if response.status_code == 200:
                return response.json()

            # Transparent fallback for Vertex AI Express Mode `AQ.` keys on auth error
            if (
                model_idx == 0
                and attempt == 0
                and response.status_code in (400, 401, 403)
                and resolved_key.startswith("AQ.")
            ):
                vertex_url = f"{VERTEX_EXPRESS_BASE}/{candidate_model}:generateContent"
                try:
                    vertex_resp = requests.post(
                        vertex_url,
                        headers=headers,
                        json=body,
                        timeout=timeout,
                    )
                    if vertex_resp.status_code == 200:
                        return vertex_resp.json()
                except requests.RequestException:
                    pass

            try:
                err_msg = response.json().get("error", {}).get("message", response.text)
            except ValueError:
                err_msg = response.text

            last_error = f"Gemini API HTTP {response.status_code} ({candidate_model}): {err_msg}"

            # Retry / failover on transient overload (503/500/504) or model unavailable (404)
            if response.status_code in (500, 502, 503, 504):
                if attempt + 1 < attempts:
                    time.sleep(2.0)
                    continue
                break
            elif response.status_code == 404:
                break
            else:
                # Auth/quota/bad-request error — do not loop endlessly
                raise GeminiAPIError(last_error)

    raise GeminiAPIError(last_error or "Gemini API request failed.")


def generate_content(
    prompt,
    system_instruction=None,
    api_key=None,
    model=None,
    temperature=0.3,
    json_mode=False,
    timeout=90,
):
    """Sends a text generation request to the Gemini REST API."""
    resolved_key = get_api_key(api_key)
    if not resolved_key:
        raise GeminiAPIError(
            "Gemini API key is not configured. Set GEMINI_API_KEY in .env "
            "or enter it in the AI Researchers page."
        )

    resolved_model = get_default_model(model)

    body = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
        },
    }

    if system_instruction:
        body["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"

    payload = _post_generate_content(resolved_key, resolved_model, body, timeout)
    return _extract_response_text(payload)


def generate_with_image(
    prompt,
    image_bytes,
    mime_type="image/png",
    system_instruction=None,
    api_key=None,
    model=None,
    temperature=0.1,
    timeout=120,
):
    """Sends a multimodal (image + text) request to the Gemini REST API."""
    resolved_key = get_api_key(api_key)
    if not resolved_key:
        raise GeminiAPIError(
            "Gemini API key is not configured. Set GEMINI_API_KEY in .env "
            "or enter it in the AI Researchers page."
        )

    resolved_model = get_default_model(model)

    encoded_image = base64.b64encode(image_bytes).decode("ascii")

    body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "inlineData": {
                            "mimeType": mime_type,
                            "data": encoded_image,
                        }
                    },
                    {"text": prompt},
                ],
            }
        ],
        "generationConfig": {
            "temperature": temperature,
        },
    }

    if system_instruction:
        body["systemInstruction"] = {
            "parts": [{"text": system_instruction}]
        }

    payload = _post_generate_content(resolved_key, resolved_model, body, timeout)
    return _extract_response_text(payload)


def test_connection(api_key=None, model=None):
    """Tests connectivity and validity of the Gemini API key."""
    resolved_model = get_default_model(model)
    try:
        reply = generate_content(
            "Reply with exactly: OK",
            api_key=api_key,
            model=resolved_model,
            temperature=0.0,
            timeout=45,
        )
        return {
            "ok": True,
            "model": resolved_model,
            "message": f"Connected to {resolved_model} ({reply.strip()[:40]})",
        }
    except GeminiAPIError as exc:
        return {
            "ok": False,
            "model": resolved_model,
            "message": str(exc),
        }
