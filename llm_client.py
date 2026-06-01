"""
llm_client.py
Centralised LLM provider configuration.
Set LLM_PROVIDER in .env to switch between providers.

Supported providers:
  openai   — OpenAI (gpt-4o-mini)
  grok     — xAI Grok (grok-3, grok-3-mini)
  groq     — Groq (llama-3.3-70b-versatile)
  deepseek — DeepSeek (deepseek-chat)
  kimi     — Moonshot Kimi (moonshot-v1-32k, moonshot-v1-8k)
  moonshot — alias for kimi

Embeddings always use OpenAI (text-embedding-3-small) regardless of provider,
because the other providers do not offer an embeddings endpoint.
If OPENAI_API_KEY is not set when using a non-OpenAI provider, semantic
similarity scoring is gracefully skipped.
"""

import os
import re as _re
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ── Provider registry ─────────────────────────────────────────────────────────

_PROVIDERS: dict[str, dict] = {
    "openai": {
        "env_key":      "OPENAI_API_KEY",
        "base_url":     None,
        "chat_model":   "gpt-4o-mini",
        "strong_model": "gpt-4o-mini",
    },
    "grok": {
        "env_key":      "GROK_API_KEY",
        "base_url":     None,
        "chat_model":   "grok-3-mini",
        "strong_model": "grok-3",
    },
    "groq": {
        "env_key":      "GROQ_API_KEY",
        "base_url":     "https://api.groq.com/openai/v1",
        "chat_model":   "llama-3.3-70b-versatile",
        "strong_model": "llama-3.3-70b-versatile",
    },
    "deepseek": {
        "env_key":      "DEEPSEEK_API_KEY",
        "base_url":     "https://api.deepseek.com/v1",
        "chat_model":   "deepseek-chat",
        "strong_model": "deepseek-chat",
    },
    "kimi": {
        "env_key":      "KIMI_API_KEY",
        "base_url":     "https://api.moonshot.ai/v1",
        "chat_model":   "moonshot-v1-8k",
        "strong_model": "moonshot-v1-32k",
    },
    "moonshot": {
        "env_key":      "KIMI_API_KEY",
        "base_url":     "https://api.moonshot.ai/v1",
        "chat_model":   "moonshot-v1-8k",
        "strong_model": "moonshot-v1-32k",
    },
}

EMBED_MODEL = "text-embedding-3-small"


# ── Internal helpers ──────────────────────────────────────────────────────────

def _active_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "openai").lower().strip()
    if provider not in _PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{provider}'. "
            f"Choose from: {', '.join(_PROVIDERS)}"
        )
    return provider


# ── Public API ────────────────────────────────────────────────────────────────

def get_client() -> OpenAI:
    """Return a configured OpenAI-compatible client for the active provider."""
    provider = _active_provider()
    cfg      = _PROVIDERS[provider]
    api_key  = os.getenv(cfg["env_key"])
    if not api_key:
        raise ValueError(
            f"Missing {cfg['env_key']} for provider '{provider}'. "
            f"Set it in your .env file."
        )
    kwargs: dict = {"api_key": api_key}
    if cfg["base_url"]:
        kwargs["base_url"] = cfg["base_url"]
    return OpenAI(**kwargs)


def get_model(strong: bool = False) -> str:
    """
    Return the appropriate model name for the active provider.
    Use strong=True for tasks that need the most capable model
    (expected-answer generation, deep validation).
    Use strong=False (default) for lighter tasks (question generation,
    scoring, chunk selection).
    """
    provider = _active_provider()
    key      = "strong_model" if strong else "chat_model"
    return _PROVIDERS[provider][key]


def get_embed_client() -> OpenAI | None:
    """
    Return an OpenAI client for embeddings, or None if OPENAI_API_KEY is
    not set (caller should gracefully skip semantic scoring).
    Embeddings always use OpenAI regardless of the active chat provider.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    return OpenAI(api_key=api_key)


def call_with_retry(client: OpenAI, *, model: str, messages: list, temperature: float = 0.1,
                    max_tokens: int = None, max_retries: int = 8):
    """chat.completions.create with automatic back-off on 429 rate-limit errors."""
    kwargs = {"model": model, "messages": messages, "temperature": temperature}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens

    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except Exception as e:
            err = str(e)
            if "429" not in err and "rate_limit" not in err.lower():
                raise
            # Parse "Please try again in Xm Y.Zs" from Groq/OpenAI error messages
            m = _re.search(r"try again in (\d+)m([\d.]+)s", err, _re.IGNORECASE)
            if m:
                wait = int(m.group(1)) * 60 + float(m.group(2)) + 5
            else:
                m2 = _re.search(r"try again in ([\d.]+)s", err, _re.IGNORECASE)
                wait = float(m2.group(1)) + 5 if m2 else 60 * (2 ** attempt)
            print(f"    ⏳ Rate limit — waiting {wait:.0f}s (attempt {attempt + 1}/{max_retries})...")
            time.sleep(wait)

    raise RuntimeError(f"Rate limit: max retries ({max_retries}) exceeded")
