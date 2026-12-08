"""Claude access for every agent, through the official Anthropic SDK."""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, TypeVar

import anthropic
from pydantic import BaseModel

DEFAULT_MODEL = os.environ.get("PIPELINE_MODEL", "claude-opus-5-5")
# On a safety-classifier refusal, the API re-runs the request on a fallback model in the same call.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WEB_SEARCH_TOOL = {"type": "web_search_20260209", "name": "web_search", "max_uses": 5}

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """A non-retryable model failure (refusal, truncated or unparseable output)."""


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
            row["input_tokens"] += (getattr(usage, "input_tokens", 0) or 0) + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            row["output_tokens"] += getattr(usage, "output_tokens", 0) or 0

    def as_dict(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {role: dict(row) for role, row in self.by_role.items()}


def _check_stop(response: Any) -> None:
    if response.stop_reason == "refusal":
        raise LLMError(f"Request was declined: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise LLMError("Response was cut off at max_tokens")


class LLM:
    def __init__(self, client: anthropic.Anthropic | None = None, model: str = DEFAULT_MODEL, timeout: float = 180.0):
        # The pipeline's retry layer owns retries, so the SDK's own retries are off.
        self.client = client or anthropic.Anthropic(max_retries=0, timeout=timeout)
        self.model = model
        self.usage = Usage()

    def structured(self, *, role: str, system: str, prompt: str, schema: type[T], effort: str = "medium", max_tokens: int = 16000) -> T:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=max_tokens,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": effort},
            output_format=schema,
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        self.usage.add(role, response.usage)
        _check_stop(response)
        if response.parsed_output is None:
            raise LLMError("No structured output in response")
        return response.parsed_output

    def text(self, *, role: str, system: str, prompt: str, effort: str = "medium", web_search: bool = False, max_tokens: int = 16000) -> TextResult:
        messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
        extra = {"tools": [WEB_SEARCH_TOOL]} if web_search else {}
        parts: list[str] = []
        sources: dict[str, None] = {}
        for _ in range(6):  # a long server-tool turn can pause; resume it a few times
            response = self.client.beta.messages.create(
                model=self.model,
                max_tokens=max_tokens,
                betas=[FALLBACK_BETA],
                fallbacks="default",
                output_config={"effort": effort},
                system=system,
                messages=messages,
                **extra,
            )
            self.usage.add(role, response.usage)
            for block in response.content:
                if block.type == "text":
                    parts.append(block.text)
                    for citation in getattr(block, "citations", None) or []:
                        if getattr(citation, "url", None):
                            sources.setdefault(citation.url, None)
                elif block.type == "web_search_tool_result" and isinstance(block.content, list):
                    for result in block.content:
                        if getattr(result, "url", None):
                            sources.setdefault(result.url, None)
            if response.stop_reason != "pause_turn":
                break
            messages = [*messages, {"role": "assistant", "content": response.content}]
        _check_stop(response)
        return TextResult(text="".join(parts).strip(), sources=list(sources))
