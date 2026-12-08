"""LLM access for every agent: OpenRouter's OpenAI-compatible API, free models by default.

Override the model with OPENROUTER_MODEL and the fallbacks with OPENROUTER_FALLBACK_MODELS.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from agent_pipeline.reliability import TransientError

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
# OpenRouter tries these in order when the main model is rate-limited or down.
DEFAULT_FALLBACKS = ("google/gemma-4-31b-it:free", "nvidia/nemotron-3-ultra-550b-a55b:free")

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A non-retryable model failure, such as output that never validates."""


class EmptyResponseError(TransientError):
    """Free providers sometimes answer 200 with an error body and no choices; worth retrying."""


@dataclass
class TextResult:
    text: str
    sources: list[str] = field(default_factory=list)


class Usage:
    """Thread-safe token counter, broken down by agent role."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_role: dict[str, dict[str, int]] = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0})

    def add(self, role: str, usage: Any) -> None:
        with self._lock:
            row = self.by_role[role]
            row["calls"] += 1
            row["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            row["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0

    def as_dict(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {role: dict(row) for role, row in self.by_role.items()}


def model_settings() -> tuple[str, list[str]]:
    model = os.environ.get("OPENROUTER_MODEL", DEFAULT_MODEL)
    env_fallbacks = os.environ.get("OPENROUTER_FALLBACK_MODELS")
    fallbacks = env_fallbacks.split(",") if env_fallbacks is not None else list(DEFAULT_FALLBACKS)
    return model, [m.strip() for m in fallbacks if m.strip() and m.strip() != model]


def extract_json(text: str) -> str:
    """Pull the JSON object out of a reply that may wrap it in prose or a code fence."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    return text[start : end + 1]


class LLM:
    def __init__(self, client: Any = None, model: str | None = None, timeout: float = 180.0):
        if client is None:
            from dotenv import load_dotenv
            from openai import OpenAI

            load_dotenv()
            key = os.environ.get("OPENROUTER_API_KEY")
            if not key:
                raise SystemExit("OPENROUTER_API_KEY is not set. Copy .env.example to .env and add your key from https://openrouter.ai/keys")
            # The pipeline's retry layer owns retries, so the SDK's own retries are off.
            client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=key, max_retries=0, timeout=timeout,
                            default_headers={"X-Title": "multi-agent-pipeline"})
        self.client = client
        self.model, self.fallbacks = model_settings()
        if model:
            self.model = model
        self.usage = Usage()

    def _chat(self, role: str, messages: list[dict], max_tokens: int, **extra: Any) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0.2,
            extra_body={"models": [self.model, *self.fallbacks]} if self.fallbacks else None,
            **extra,
        )
        if not getattr(response, "choices", None):
            raise EmptyResponseError(f"provider returned no choices: {getattr(response, 'model_extra', None)}")
        self.usage.add(role, getattr(response, "usage", None))
        return response.choices[0].message.content or ""

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T], max_tokens: int = 4096) -> T:
        """JSON validated against ``schema``; the model gets one chance to repair invalid output."""
        messages: list[dict] = [
            {"role": "system", "content": f"{system}\n\nReply with only a JSON object that matches this JSON Schema, and no other text:\n{json.dumps(schema.model_json_schema())}"},
            {"role": "user", "content": prompt},
        ]
        for attempt in (1, 2):
            text = self._chat(role, messages, max_tokens, response_format={"type": "json_object"})
            try:
                return schema.model_validate_json(extract_json(text))
            except (ValueError, ValidationError) as exc:
                if attempt == 2:
                    raise LLMError(f"{role}: model did not return valid {schema.__name__} JSON: {exc}") from exc
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": f"That reply was not valid: {exc}. Reply again with only the corrected JSON object."},
                ]
        raise AssertionError("unreachable")

    def text(self, *, role: str, system: str, prompt: str, max_tokens: int = 4096) -> TextResult:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        return TextResult(text=self._chat(role, messages, max_tokens).strip())
