"""Shared Groq LLM layer for AskAgent.

Why this module exists
----------------------
The project specification targets `llama-3.3-70b-versatile` (main) and
`llama-3.1-8b-instant` (fast CRAG grading).  Some Groq accounts (including the
one used to build this repository) do not expose those models any more.  This
module keeps the requested model names as the defaults, but resolves them
against the account's live model list and transparently falls back to the best
available Groq chat model.  It also centralises:

* `.env` loading from the project root (works from any working directory),
* rate-limit aware retries with exponential backoff,
* structured output with function-calling, JSON-schema and plain-JSON
  fallbacks (the free Groq tier is occasionally picky),
* reasoning-model handling for gpt-oss models.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Type, TypeVar

import requests
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Requested models (as per the assignment).  Override with env vars if needed.
MAIN_MODEL = os.getenv("GROQ_MAIN_MODEL", "llama-3.3-70b-versatile")
FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "llama-3.1-8b-instant")
# The model that writes the final answer.  Defaults to the main model, but can be
# pointed at a stronger model when the account's daily budget allows it.
ANSWER_MODEL = os.getenv("GROQ_ANSWER_MODEL", MAIN_MODEL)

MODELS_URL = "https://api.groq.com/openai/v1/models"
FALLBACKS: dict[str, tuple[str, ...]] = {
    "llama-3.3-70b-versatile": ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"),
    "llama-3.1-8b-instant": ("openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"),
}
NON_CHAT_MARKERS = ("whisper", "orpheus", "guard", "tts", "embedding")

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_THROTTLE_LOCK = threading.Lock()
_LAST_CALL = 0.0
MIN_INTERVAL = float(os.getenv("GROQ_MIN_INTERVAL", "0.35"))


# --------------------------------------------------------------------------------------
# Model discovery / resolution
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=1)
def available_models() -> tuple[str, ...]:
    """Live model ids for the configured key (empty tuple if discovery fails)."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        return ()
    try:
        resp = requests.get(MODELS_URL, headers={"Authorization": f"Bearer {key}"}, timeout=20)
        resp.raise_for_status()
        ids = [item.get("id", "") for item in resp.json().get("data", [])]
        return tuple(i for i in ids if i)
    except Exception:
        return ()


def _is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(marker in low for marker in NON_CHAT_MARKERS)


@lru_cache(maxsize=32)
def resolve_model(preferred: str) -> str:
    """Return `preferred` when the account exposes it, else the best fallback."""
    available = available_models()
    if not available:
        return preferred
    if preferred in available:
        return preferred
    for candidate in FALLBACKS.get(preferred, ()):
        if candidate in available:
            return candidate
    for candidate in available:
        if _is_chat_model(candidate) and any(tag in candidate.lower() for tag in ("gpt-oss", "qwen", "llama")):
            return candidate
    for candidate in available:
        if _is_chat_model(candidate):
            return candidate
    return preferred


def candidates_for(model: str) -> list[str]:
    """Ordered unique candidates, starting with the resolved model."""
    out: list[str] = []

    def add(name: str) -> None:
        resolved = resolve_model(name)
        if resolved not in out:
            out.append(resolved)

    add(model)
    for fb in FALLBACKS.get(model, ()):
        add(fb)
    resolved = resolve_model(model)
    for fb in FALLBACKS.get(resolved, ()):
        add(fb)
    # Last-resort: any suitable chat model the account exposes.
    for name in available_models():
        if _is_chat_model(name) and name not in out:
            out.append(name)
    return out


def model_status() -> dict[str, Any]:
    """Small dict used by the Streamlit sidebar / evaluation report."""
    main_resolved = resolve_model(MAIN_MODEL)
    fast_resolved = resolve_model(FAST_MODEL)
    return {
        "preferred_main": MAIN_MODEL,
        "resolved_main": main_resolved,
        "preferred_fast": FAST_MODEL,
        "resolved_fast": fast_resolved,
        "preferred_answer": ANSWER_MODEL,
        "resolved_answer": resolve_model(ANSWER_MODEL),
        "main_fallback": main_resolved != MAIN_MODEL,
        "fast_fallback": fast_resolved != FAST_MODEL,
        "available": list(available_models()),
    }


def _is_reasoning_model(model: str) -> bool:
    return "gpt-oss" in model.lower()


# --------------------------------------------------------------------------------------
# LLM construction + throttling
# --------------------------------------------------------------------------------------
@lru_cache(maxsize=32)
def get_llm(model: str = MAIN_MODEL, temperature: float = 0.0, max_tokens: int = 1500) -> ChatGroq:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your key.")
    resolved = resolve_model(model)
    kwargs: dict[str, Any] = {
        "model": resolved,
        "temperature": temperature,
        "api_key": key,
        "max_retries": 0,
        "timeout": 90,
        "max_tokens": max_tokens,
    }
    if _is_reasoning_model(resolved):
        # Keep reasoning short so structured JSON and citations fit in max_tokens.
        kwargs["reasoning_effort"] = "low"
        kwargs["reasoning_format"] = "hidden"
    return ChatGroq(**kwargs)


def _throttle() -> None:
    global _LAST_CALL
    with _THROTTLE_LOCK:
        now = time.monotonic()
        wait = _LAST_CALL + MIN_INTERVAL - now
        if wait > 0:
            time.sleep(wait)
        _LAST_CALL = time.monotonic()


# --------------------------------------------------------------------------------------
# Error classification + retries
# --------------------------------------------------------------------------------------
def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}".lower()


def _is_model_error(exc: Exception) -> bool:
    text = _error_text(exc)
    return ("model_not_found" in text or "does not exist" in text
            or ("404" in text and "model" in text))


def _is_daily_quota(exc: Exception) -> bool:
    """True when the per-day token budget for this model is used up.

    Retrying cannot help: the caller must switch to another model instead.
    """
    text = _error_text(exc)
    return ("tokens per day" in text or "per day (tpd)" in text
            or ("tpd" in text and "rate limit" in text))


def _is_retryable(exc: Exception) -> bool:
    text = _error_text(exc)
    return any(marker in text for marker in (
        "429", "rate limit", "rate_limit", "too many requests", "timeout", "timed out",
        "overloaded", "503", "502", "500", "504", "connection reset", "temporarily unavailable",
        "connection error", "connection aborted", "connection refused", "max retries exceeded",
        "failed to establish", "apiconnectionerror", "econnreset", "remote end closed",
        "network is unreachable", "getaddrinfo",
    ))


def _retry_delay(exc: Exception, attempt: int) -> float:
    text = str(exc)
    match = re.search(r"try again in\s+([\d.]+)\s*(ms|s)", text, flags=re.I)
    if match:
        value = float(match.group(1))
        return value / 1000.0 if match.group(2).lower() == "ms" else value
    return min(2.0 ** attempt, 20.0)


def _invoke_with_retries(runnable, messages, attempts: int = 6):
    last: Exception | None = None
    for attempt in range(attempts):
        _throttle()
        try:
            return runnable.invoke(messages)
        except Exception as exc:  # noqa: BLE001 - provider errors are varied
            last = exc
            if _is_model_error(exc) or _is_daily_quota(exc):
                raise
            if _is_retryable(exc) and attempt < attempts - 1:
                time.sleep(_retry_delay(exc, attempt))
                continue
            raise
    raise last  # type: ignore[misc]


# --------------------------------------------------------------------------------------
# Public text / structured helpers
# --------------------------------------------------------------------------------------
def invoke_text(messages, model: str = MAIN_MODEL, temperature: float = 0.0,
                max_tokens: int = 1500) -> str:
    """Invoke a chat model and return plain text. Falls back across models.

    Besides `model_not_found`, an exhausted per-day token budget also triggers
    the next candidate: on the free Groq tier one model can run dry while
    another still has headroom.
    """
    last: Exception | None = None
    for candidate in candidates_for(model):
        try:
            llm = get_llm(candidate, temperature, max_tokens)
            response = _invoke_with_retries(llm, messages)
            content = getattr(response, "content", response)
            if content is None:
                content = ""
            if isinstance(content, list):
                content = "".join(part.get("text", "") if isinstance(part, dict) else str(part)
                                  for part in content)
            return str(content).strip()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if _is_model_error(exc) or _is_daily_quota(exc):
                continue
            raise
    raise last if last else RuntimeError("No Groq chat model could be invoked.")


def _extract_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("No JSON object found in model output.")
    return json.loads(match.group(0))


def invoke_structured(schema: Type[SchemaT], messages, model: str = MAIN_MODEL,
                      temperature: float = 0.0, max_tokens: int = 1400) -> SchemaT | None:
    """Structured output with three layers of fallback.

    1. Groq function calling (best support across Llama / gpt-oss).
    2. Groq JSON-schema response format.
    3. Plain-text request for a JSON object + Pydantic validation.

    Returns None only when every strategy fails; callers must have a safe
    deterministic fallback.
    """
    schema_json = json.dumps(schema.model_json_schema())
    last_error: Exception | None = None

    for candidate in candidates_for(model):
        try:
            llm = get_llm(candidate, temperature, max_tokens)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            continue

        for method in ("function_calling", "json_schema"):
            try:
                runnable = llm.with_structured_output(schema, method=method)
                result = _invoke_with_retries(runnable, messages, attempts=4)
                if result is not None:
                    return result
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if _is_model_error(exc) or _is_daily_quota(exc):
                    break
                # A method-specific failure: try the next method.

        try:
            fallback_messages = list(messages) + [
                ("human", "Return ONLY one valid JSON object that matches this JSON schema "
                          f"(no markdown, no commentary):\n{schema_json}")
            ]
            raw = _invoke_with_retries(
                get_llm(candidate, temperature, max_tokens), fallback_messages, attempts=3
            )
            content = getattr(raw, "content", raw)
            return schema.model_validate(_extract_json(str(content)))
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if _is_model_error(exc) or _is_daily_quota(exc):
                continue

    if last_error is not None:
        return None
    return None


def describe_error(exc: Exception) -> str:
    """Compact one-line error useful in the UI and evaluation logs."""
    text = str(exc).replace("\n", " ").strip()
    return text[:400] if text else type(exc).__name__


def reset_caches() -> None:
    """Clear model discovery caches (used by tests / the Streamlit sidebar)."""
    available_models.cache_clear()
    resolve_model.cache_clear()
    get_llm.cache_clear()
