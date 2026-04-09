"""
Groq- and OpenAI-compatible chat helpers for LLM-powered agents.

Uses the official ``openai`` Python package. When ``GROQ_API_KEY`` is set, requests
are sent to Groq's OpenAI-compatible endpoint; otherwise ``OPENAI_API_KEY`` is
used with the default OpenAI host.

Environment variables:
    GROQ_API_KEY, GROQ_MODEL (optional)
    OPENAI_API_KEY, OPENAI_MODEL (fallback)

The project-root ``.env`` is loaded on import so agents work when imported before
``app.py`` runs.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"

_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(_ROOT / ".env")
except ImportError:
    pass


def clean_llm_json_text(raw: str) -> str:
    """
    Strip optional Markdown fences (```json ... ```) from model output.

    Args:
        raw: Assistant message text that should contain JSON.

    Returns:
        Inner text suitable for :func:`json.loads`.
    """
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text).strip()
    return text.strip()


def _groq_config() -> Optional[Tuple[str, str]]:
    """
    Read Groq credentials from the environment.

    Returns:
        ``(api_key, model_name)`` if ``GROQ_API_KEY`` is set, else ``None``.
    """
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        return None
    model = (os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"
    return key, model


def _openai_config() -> Optional[Tuple[str, str]]:
    """
    Read OpenAI credentials from the environment.

    Returns:
        ``(api_key, model_name)`` if ``OPENAI_API_KEY`` is set, else ``None``.
    """
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key:
        return None
    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip() or "gpt-4o-mini"
    return key, model


def openai_chat(
    system_prompt: str,
    user_message: str,
    *,
    max_tokens: int = 1500,
    model: str | None = None,
    temperature: float = 0.3,
) -> str:
    """
    Run a single chat completion and return the assistant's text.

    Prefers Groq when configured; raises :class:`RuntimeError` if no provider key exists.

    Args:
        system_prompt: System role content (instructions, JSON schema, etc.).
        user_message: User role content (query or structured payload).
        max_tokens: Upper bound on completion length.
        model: Optional model override; otherwise env default for the active backend.
        temperature: Sampling temperature (lower = more deterministic).

    Returns:
        Stripped assistant message string.

    Raises:
        RuntimeError: Missing API keys, missing ``openai`` package, or API failure
            propagated by the SDK.
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("openai package is required: pip install openai") from e

    groq = _groq_config()
    if groq:
        api_key, default_model = groq
        base_url = GROQ_BASE_URL
        m = (model or default_model).strip()
        backend = "Groq"
    else:
        oa = _openai_config()
        if not oa:
            raise RuntimeError(
                "No LLM API key set. Add GROQ_API_KEY to `.env` (recommended) next to app.py, "
                "or OPENAI_API_KEY as a fallback. Example:\n"
                "  GROQ_API_KEY=gsk_...\n"
                "  GROQ_MODEL=llama-3.3-70b-versatile"
            )
        api_key, default_model = oa
        base_url = None
        m = (model or default_model).strip()
        backend = "OpenAI"

    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    logger.debug("[%s] chat.completions model=%s", backend, m)

    resp = client.chat.completions.create(
        model=m,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    msg = resp.choices[0].message
    return (msg.content or "").strip()
