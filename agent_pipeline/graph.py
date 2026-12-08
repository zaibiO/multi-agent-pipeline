"""The LangGraph: plan -> parallel workers -> gate -> write -> judge -> (revise | research more | finish)."""

from __future__ import annotations

import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from agent_pipeline import prompts
from agent_pipeline.reliability import RetriesExhausted, RetrySettings, call_with_retries, is_transient
from agent_pipeline.schemas import JudgeVerdict, Plan, SubTask, WorkerResult
from agent_pipeline.search import format_hits, web_search


@dataclass(frozen=True)
class Settings:
    max_subtasks: int = 4
    pass_threshold: int = 4  # every rubric criterion must score at least this (1-5)
    max_rounds: int = 2  # judge-driven revision rounds after the first draft
    min_success_ratio: float = 0.5  # below this share of successful workers, stop instead of writing
    web_search: bool = True  # free DuckDuckGo search for workers
    search_results: int = 5
    retry: RetrySettings = field(default_factory=RetrySettings)


class PipelineState(TypedDict, total=False):
    task: str
    subtasks: list[SubTask]
    results: Annotated[list[WorkerResult], operator.add]  # parallel workers append here
    draft: str
    verdict: JudgeVerdict | None
    round: int
    status: str  # running | ok | degraded | below_threshold | unjudged | failed
    events: Annotated[list[dict], operator.add]


def _event(node: str, started: float, **details: Any) -> dict:
    return {"node": node, "ms": round((time.perf_counter() - started) * 1000, 1), **details}


def _format_findings(results: list[WorkerResult]) -> str:
    blocks = []
    for r in results:
        if r.status == "ok":
            sources = "\n".join(f"- {s}" for s in r.sources[:8]) or "- (model knowledge, no web sources)"
            blocks.append(f'<finding id="{r.subtask_id}">\nQuestion: {r.question}\n{r.findings}\nSources:\n{sources}\n</finding>')
        else:
            blocks.append(f'<missing id="{r.subtask_id}">\nQuestion: {r.question}\nThis worker failed: {r.error}\n</missing>')
    return "\n\n".join(blocks)


def build_graph(llm: Any, settings: Settings = Settings(), searcher=web_search):
    # --- nodes ------------------------------------------------------------------------

    def plan(state: PipelineState) -> dict:
        started = time.perf_counter()
        try:
            result, attempts = call_with_retries(
                lambda: llm.structured(
                    role="planner",
                    system=prompts.PLANNER.format(max_subtasks=settings.max_subtasks),
                    prompt=state["task"],
                    schema=Plan,
                ),
                settings.retry,
            )
            subtasks = result.subtasks[: settings.max_subtasks]
            if not subtasks:
                raise ValueError("planner returned no subtasks")
            return {"subtasks": subtasks, "round": 0, "status": "running", "events": [_event("plan", started, attempts=attempts, subtasks=len(subtasks))]}
        except (RetriesExhausted, ValueError) as exc:
            # Fallback: treat the whole task as one subtask rather than giving up.
            fallback = [SubTask(id="task", question=state["task"], why="planner failed; researching the task directly")]
            return {"subtasks": fallback, "round": 0, "status": "degraded", "events": [_event("plan", started, error=str(exc), fallback=True)]}

    def worker(payload: dict) -> dict:
        subtask: SubTask = payload["subtask"]
        started = time.perf_counter()
        hits, search_error = [], None
        if settings.web_search:
            try:
                hits = searcher(subtask.question, settings.search_results)
            except Exception as exc:  # noqa: BLE001 - search is best-effort; the worker carries on without it
                search_error = f"{type(exc).__name__}: {exc}"
        context = (
            f"<search_results>\n{format_hits(hits)}\n</search_results>"
            if hits
            else "No web search results are available. Answer from your own knowledge and say that you did."
        )
        prompt = f"<overall_task>{payload['task']}</overall_task>\n<your_question>{subtask.question}</your_question>\n\n{context}"
        try:
            out, attempts = call_with_retries(
                lambda: llm.text(role="worker", system=prompts.WORKER, prompt=prompt),
                settings.retry,
            )
            result = WorkerResult(subtask_id=subtask.id, question=subtask.question, round=payload["round"], status="ok",
                                  findings=out.text, sources=[h.url for h in hits] or out.sources, attempts=attempts)
        except RetriesExhausted as exc:
            # Isolate the failure: record it and let the other workers' results carry on.
            result = WorkerResult(subtask_id=subtask.id, question=subtask.question, round=payload["round"], status="failed",
                                  attempts=exc.attempts, error=str(exc.cause))
        result.duration_ms = round((time.perf_counter() - started) * 1000, 1)
        event = _event(f"worker:{subtask.id}", started, status=result.status, attempts=result.attempts, search_hits=len(hits))
        if search_error:
            event["search_error"] = search_error
        return {"results": [result], "events": [event]}

    def gate(state: PipelineState) -> dict:
        started = time.perf_counter()
        batch = [r for r in state["results"] if r.round == state["round"]]
        ok = sum(r.status == "ok" for r in batch)
        ratio = ok / len(batch) if batch else 0.0
        status = state["status"]
        if state["round"] == 0 and ratio < settings.min_success_ratio:
            status = "failed"
        elif ok < len(batch):
            status = "degraded"
        return {"status": status, "events": [_event("gate", started, ok=ok, total=len(batch))]}

    def write(state: PipelineState) -> dict:
        started = time.perf_counter()
        prompt = f"<task>{state['task']}</task>\n\n<findings>\n{_format_findings(state['results'])}\n</findings>"
        if state.get("verdict") and state.get("draft"):
            feedback = "\n".join(f"- {f}" for f in state["verdict"].feedback)
            prompt += f"\n\n<previous_draft>\n{state['draft']}\n</previous_draft>\n<reviewer_feedback>\n{feedback}\n</reviewer_feedback>"
        # No try/except: transient errors are retried by LangGraph's RetryPolicy on this
        # node; anything else fails the run, because there is no report without a writer.
        out = llm.text(role="writer", system=prompts.WRITER, prompt=prompt)
        return {"draft": out.text, "events": [_event("write", started, round=state["round"], chars=len(out.text))]}

    def judge(state: PipelineState) -> dict:
        started = time.perf_counter()
        try:
            verdict, attempts = call_with_retries(
                lambda: llm.structured(
                    role="judge",
                    system=prompts.JUDGE,
                    prompt=f"<task>{state['task']}</task>\n\n<findings>\n{_format_findings(state['results'])}\n</findings>\n\n<report>\n{state['draft']}\n</report>",
                    schema=JudgeVerdict,
                ),
                settings.retry,
            )
        except RetriesExhausted as exc:
            return {"verdict": None, "status": "unjudged", "events": [_event("judge", started, error=str(exc))]}
        return {
            "verdict": verdict,
            "round": state["round"] + 1,
            "events": [_event("judge", started, attempts=attempts, min_score=verdict.min_score(), scores={s.criterion: s.score for s in verdict.scores})],
        }

    def finish(state: PipelineState) -> dict:
        status = state["status"]
        verdict = state.get("verdict")
        if status == "running":
            status = "ok"
        if verdict is not None and verdict.min_score() < settings.pass_threshold and status in ("ok", "degraded"):
            status = "below_threshold"
        return {"status": status}

    # --- routing ----------------------------------------------------------------------

    def fan_out(state: PipelineState) -> list[Send]:
        return [Send("worker", {"subtask": s, "task": state["task"], "round": 0}) for s in state["subtasks"]]

    def after_gate(state: PipelineState) -> str:
        return "finish" if state["status"] == "failed" else "write"

    def after_judge(state: PipelineState) -> str | list[Send]:
        verdict = state.get("verdict")
        if verdict is None or verdict.min_score() >= settings.pass_threshold or state["round"] > settings.max_rounds:
            return "finish"
        if verdict.follow_up_questions:
            # The judge found gaps in the research itself: send new workers before rewriting.
            return [
                Send("worker", {"subtask": SubTask(id=f"followup-{state['round']}-{i}", question=q, why="judge follow-up"),
                                "task": state["task"], "round": state["round"]})
                for i, q in enumerate(verdict.follow_up_questions[: settings.max_subtasks])
            ]
        return "write"

    graph = StateGraph(PipelineState)
    graph.add_node("plan", plan)
    graph.add_node("worker", worker)
    graph.add_node("gate", gate)
    graph.add_node("write", write, retry_policy=RetryPolicy(max_attempts=settings.retry.max_attempts, initial_interval=settings.retry.base_delay, retry_on=is_transient))
    graph.add_node("judge", judge)
    graph.add_node("finish", finish)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", fan_out, ["worker"])
    graph.add_edge("worker", "gate")  # runs once, after every parallel worker finishes
    graph.add_conditional_edges("gate", after_gate, ["write", "finish"])
    graph.add_edge("write", "judge")
    graph.add_conditional_edges("judge", after_judge, ["worker", "write", "finish"])
    graph.add_edge("finish", END)
    return graph.compile()
