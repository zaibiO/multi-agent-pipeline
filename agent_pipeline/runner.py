"""Run the graph and package the outcome."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from collections.abc import Callable

from agent_pipeline.graph import Settings, build_graph
from agent_pipeline.search import web_search
from agent_pipeline.schemas import JudgeVerdict, WorkerResult


@dataclass
class PipelineOutput:
    task: str
    status: str
    report: str
    verdict: JudgeVerdict | None
    results: list[WorkerResult]
    events: list[dict]
    usage: dict[str, dict[str, int]]
    seconds: float
    error: str | None = None


def run_pipeline(
    task: str,
    llm: Any,
    settings: Settings = Settings(),
    max_concurrency: int = 3,  # free models allow ~20 requests/minute; keep bursts small
    searcher: Callable = web_search,
) -> PipelineOutput:
    graph = build_graph(llm, settings, searcher)
    started = time.perf_counter()
    state: dict[str, Any] = {"task": task, "results": [], "events": []}
    error = None
    try:
        # stream_mode="values" yields the full state after each step, so a crash
        # mid-run still leaves us the last good state to report from.
        for state in graph.stream(state, {"max_concurrency": max_concurrency, "recursion_limit": 50}, stream_mode="values"):
            pass
    except Exception as exc:  # noqa: BLE001 - surface as a failed run, keep partial results
        error = f"{type(exc).__name__}: {exc}"
    return PipelineOutput(
        task=task,
        status="failed" if error else state.get("status", "failed"),
        report=state.get("draft", ""),
        verdict=state.get("verdict"),
        results=state.get("results", []),
        events=state.get("events", []),
        usage=llm.usage.as_dict(),
        seconds=round(time.perf_counter() - started, 2),
        error=error,
    )
