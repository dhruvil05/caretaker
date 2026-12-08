"""
compression/compressor.py
Main compression router. Where summaries are made comes from config.json:
  compression_provider  "local" (default) | "anthropic" | "openai"
  compression_model     the model name ("local" or an Anthropic model in older configs)
  compression_base_url  for "openai": any OpenAI-compatible API (OpenAI, OpenRouter, Groq,
                        Ollama, LM Studio, …), e.g. https://api.openai.com/v1
  compression_api_key   for "openai" (optional for local servers); "anthropic" uses anthropic_api_key
Anything missing, failing or unparseable falls back to the on-device summariser.
"""

import json
import logging
from typing import Tuple, List
from urllib.parse import urlparse

from caretaker.compression.templates import get_template
from caretaker.compression.keyword_generator import extract_keywords
from caretaker.compression.local_compressor import compress_local

logger = logging.getLogger(__name__)

LOCAL, ANTHROPIC, OPENAI = "local", "anthropic", "openai"
PROVIDERS = (LOCAL, ANTHROPIC, OPENAI)
HAIKU = "claude-haiku-4-5-20251001"
LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
API_TIMEOUT = 30          # seconds; a hung server must not stall the summary queue


def base_url_ok(url: str) -> bool:
    """https anywhere, or plain http only to this computer (keys never cross a network unencrypted)."""
    parsed = urlparse(url)
    if parsed.scheme == "https":
        return bool(parsed.hostname)
    return parsed.scheme == "http" and parsed.hostname in LOOPBACK_HOSTS


def summary_settings(config: dict) -> dict:
    """Where summaries are made. `ready` is False when the chosen provider is missing
    something; then summaries are made on this device."""
    text = lambda key: str(config.get(key) or "").strip()   # noqa: E731
    model = text("compression_model")
    provider = text("compression_provider").lower()
    if provider not in PROVIDERS:   # older configs: only compression_model, "local" or an Anthropic model
        provider = LOCAL if model in ("", LOCAL) else ANTHROPIC
    if model == LOCAL:
        model = ""
    base_url, api_key = "", ""
    if provider == ANTHROPIC:
        model = model or HAIKU
        api_key = text("anthropic_api_key")
        ready = bool(api_key)
    elif provider == OPENAI:
        base_url = text("compression_base_url").rstrip("/")
        api_key = text("compression_api_key")
        ready = bool(model) and base_url_ok(base_url)
    else:
        ready = False
    host = urlparse(base_url).hostname if base_url else None
    return {
        "provider": provider, "model": model, "base_url": base_url, "api_key": api_key, "ready": ready,
        "on_device": not ready or host in LOOPBACK_HOSTS,
        "sent_to": ("Anthropic" if provider == ANTHROPIC else host) if ready else None,
    }


class Compressor:
    """
    Routes compression to the configured API or the local engine.
    Usage:
        compressor = Compressor(config)
        short, keywords = compressor.compress(full_text, memory_type)
    """

    def __init__(self, config: dict):
        self.config = config
        self.target = summary_settings(config)
        self.model = self.target["model"]
        self.use_api = self.target["ready"]
        if self.use_api:
            logger.info(f"[Compressor] Mode: {self.target['provider']} API ({self.model})")
        else:
            logger.info("[Compressor] Mode: LOCAL — no API")

    def compress(self, full_text: str, memory_type: str) -> Tuple[str, List[str]]:
        """
        Compress full_text into SHORT + KEYWORDS.
        Returns: (short: str, keywords: List[str])
        Automatically falls back to local if the API fails.
        """
        if not full_text or not full_text.strip():
            return ("", [])
        if not self.use_api:
            return compress_local(full_text, memory_type)
        try:
            call = self._anthropic if self.target["provider"] == ANTHROPIC else self._openai
            template = get_template(memory_type)
            raw = call(template["system"], f"{template['user_prefix']}\n\n{full_text}")
            return self._parse_response(raw.strip(), full_text, memory_type)
        except Exception as e:
            logger.warning(f"[Compressor] {self.target['provider']} API failed: {e}. Falling back to local.")
            return compress_local(full_text, memory_type)

    def _anthropic(self, system: str, prompt: str) -> str:
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("anthropic SDK not installed. Install the extra: pip install 'caretaker-mcp[anthropic]'")
        client = anthropic.Anthropic(api_key=self.target["api_key"])
        message = client.messages.create(
            model=self.model, max_tokens=200, system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text

    def _openai(self, system: str, prompt: str) -> str:
        import httpx
        key = self.target["api_key"]
        # No max_tokens: newer OpenAI models reject it; the prompt asks for a short JSON answer.
        r = httpx.post(
            f"{self.target['base_url']}/chat/completions",
            json={"model": self.model, "messages": [{"role": "system", "content": system},
                                                    {"role": "user", "content": prompt}]},
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=API_TIMEOUT,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""

    def _parse_response(self, raw: str, full_text: str, memory_type: str) -> Tuple[str, List[str]]:
        """
        Parse the model's JSON answer. Fallback to local if parse fails.
        """
        # The JSON object only: drops code fences and any text or <think> block around it.
        cleaned = raw[raw.find("{"):raw.rfind("}") + 1]

        try:
            data = json.loads(cleaned)
            short = str(data.get("short", "")).strip()
            keywords = data.get("keywords", [])

            # Validate
            if not short:
                raise ValueError("Empty short field")
            if not isinstance(keywords, list):
                keywords = extract_keywords(short)

            # Ensure keyword count bounds
            if len(keywords) < 3:
                keywords += extract_keywords(full_text, max_keywords=7 - len(keywords))
            keywords = keywords[:7]

            return (short, keywords)

        except (json.JSONDecodeError, ValueError, KeyError, AttributeError) as e:
            logger.warning(f"[Compressor] Failed to parse API response: {e}. Using local fallback.")
            return compress_local(full_text, memory_type)
