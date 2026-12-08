"""Failure handling: error classification, retries with backoff, and fault injection."""

from __future__ import annotations

import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import openai

T = TypeVar("T")


class TransientError(Exception):
    """A failure worth retrying (also raised by the fault injector)."""


class RetriesExhausted(Exception):
    def __init__(self, cause: BaseException, attempts: int):
        super().__init__(f"{type(cause).__name__}: {cause} (after {attempts} attempt(s))")
        self.cause = cause
        self.attempts = attempts


def is_daily_quota(exc: BaseException) -> bool:
    """OpenRouter's free tier has a per-day request cap, reported as a 429 like ordinary rate limits."""
    return "per-day" in str(exc) or "per day" in str(exc).lower()


def is_transient(exc: BaseException) -> bool:
    """Retry rate limits, overloads, server errors, timeouts and dropped connections.
    Never retry bad requests, auth errors, or invalid output: the same call fails the same way."""
    if isinstance(exc, openai.RateLimitError) and is_daily_quota(exc):
        return False  # resets in hours, not seconds: retrying only burns time
    if isinstance(exc, (TransientError, openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return False


@dataclass(frozen=True)
class RetrySettings:
    # Free OpenRouter models allow about 20 requests a minute, so back off generously.
    max_attempts: int = 4
    base_delay: float = 2.0
    max_delay: float = 30.0


def call_with_retries(
    fn: Callable[[], T],
    settings: RetrySettings,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[T, int]:
    """Run ``fn`` until it succeeds, a non-transient error occurs, or attempts run out.

    Returns ``(value, attempts)``; raises ``RetriesExhausted`` otherwise. Backoff is
    exponential with full jitter so parallel workers don't retry in lockstep.
    """
    for attempt in range(1, settings.max_attempts + 1):
        try:
            return fn(), attempt
        except Exception as exc:  # noqa: BLE001 - classified below
            if not is_transient(exc) or attempt == settings.max_attempts:
                raise RetriesExhausted(exc, attempt) from exc
            sleep(random.uniform(0, min(settings.max_delay, settings.base_delay * 2 ** (attempt - 1))))
    raise AssertionError("unreachable")


class ChaosLLM:
    """Wraps an LLM and makes a fraction of calls fail with a transient error.

    Used to show that the pipeline degrades gracefully instead of crashing.
    """

    def __init__(self, inner: Any, failure_rate: float, seed: int = 0, roles: tuple[str, ...] = ("worker",)):
        self.inner = inner
        self.failure_rate = failure_rate
        self.roles = roles
        self._rng = random.Random(seed)
        self._lock = threading.Lock()

    def _maybe_fail(self, role: str) -> None:
        with self._lock:
            roll = self._rng.random()
        if role in self.roles and roll < self.failure_rate:
            raise TransientError(f"injected failure in {role}")

    def structured(self, *, role: str, **kwargs):
        self._maybe_fail(role)
        return self.inner.structured(role=role, **kwargs)

    def text(self, *, role: str, **kwargs):
        self._maybe_fail(role)
        return self.inner.text(role=role, **kwargs)

    @property
    def usage(self):
        return self.inner.usage
