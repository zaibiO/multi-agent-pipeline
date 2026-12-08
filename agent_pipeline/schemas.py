"""Data passed between the agents."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SubTask(BaseModel):
    id: str = Field(description="Short slug, e.g. 'market-size'")
    question: str = Field(description="A self-contained research question a worker can answer alone")
    why: str = Field(description="One sentence on how this helps answer the overall task")


class Plan(BaseModel):
    subtasks: list[SubTask]


class CriterionScore(BaseModel):
    criterion: str
    score: int = Field(description="1 (poor) to 5 (excellent)")
    comment: str


class JudgeVerdict(BaseModel):
    scores: list[CriterionScore]
    feedback: list[str] = Field(description="Concrete edits that would raise the lowest scores")
    follow_up_questions: list[str] = Field(
        description="Research questions whose answers are missing from the findings. Empty if none."
    )

    def min_score(self) -> int:
        return min((s.score for s in self.scores), default=0)


class WorkerResult(BaseModel):
    subtask_id: str
    question: str
    round: int
    status: str  # "ok" | "failed"
    findings: str = ""
    sources: list[str] = []
    attempts: int = 0
    duration_ms: float = 0.0
    error: str | None = None
