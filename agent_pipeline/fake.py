"""A scripted, offline stand-in for the LLM, used by tests and `--demo`."""

from __future__ import annotations

import re

from agent_pipeline.llm import TextResult, Usage
from agent_pipeline.schemas import CriterionScore, JudgeVerdict, Plan, SubTask
from agent_pipeline.search import SearchHit


def fake_search(query: str, max_results: int = 5) -> list[SearchHit]:
    """Offline stand-in for web search."""
    return [SearchHit(title=f"About {query[:40]}", url="https://example.com/source", snippet="A relevant fact.")]

CRITERIA = ("coverage", "grounding", "clarity", "honesty")


class ScriptedLLM:
    """Plans three subtasks, answers every question, and judges with a fixed script.

    ``judge_scores`` is consumed one entry per judge call; the first entry below the
    threshold also asks one follow-up question, so the demo exercises every edge.
    """

    def __init__(self, judge_scores: tuple[int, ...] = (3, 5), follow_up: bool = True):
        self.judge_scores = list(judge_scores)
        self.follow_up = follow_up
        self.usage = Usage()
        self.calls: list[str] = []

    def structured(self, *, role: str, system: str, prompt: str, schema, effort: str = "medium", **_):
        self.calls.append(role)
        self.usage.add(role, None)  # counts the call; a scripted reply has no tokens
        if schema is Plan:
            return Plan(subtasks=[
                SubTask(id=f"part-{i}", question=f"Aspect {i} of: {prompt[:80]}", why="covers one aspect")
                for i in range(1, 4)
            ])
        if schema is JudgeVerdict:
            score = self.judge_scores.pop(0) if self.judge_scores else 5
            asks = self.follow_up and score < 4
            self.follow_up = self.follow_up and not asks  # ask only once
            return JudgeVerdict(
                scores=[CriterionScore(criterion=c, score=score, comment="scripted") for c in CRITERIA],
                feedback=[] if score >= 4 else ["Add concrete numbers to the summary."],
                follow_up_questions=["What numbers support the main claim?"] if asks else [],
            )
        raise TypeError(f"ScriptedLLM cannot produce {schema}")

    def text(self, *, role: str, system: str, prompt: str, **_) -> TextResult:
        self.calls.append(role)
        self.usage.add(role, None)
        if role == "worker":
            question = re.search(r"<your_question>(.*?)</your_question>", prompt, re.S)
            q = question.group(1) if question else prompt
            return TextResult(text=f"Findings for '{q}': three relevant facts.", sources=["https://example.com/source"])
        drafts = self.calls.count("writer")
        return TextResult(text=f"# Report (draft {drafts})\n\nSummary based on the findings.")
