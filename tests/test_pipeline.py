from dataclasses import replace

import pytest

from agent_pipeline.fake import ScriptedLLM
from agent_pipeline.graph import Settings
from agent_pipeline.reliability import RetriesExhausted, RetrySettings, TransientError, call_with_retries
from agent_pipeline.runner import run_pipeline

FAST = Settings(web_search=False, retry=RetrySettings(max_attempts=3, base_delay=0.001, max_delay=0.002))


class FlakyLLM:
    """Wraps ScriptedLLM and raises ``error`` for matching calls, ``times`` times (None = forever)."""

    def __init__(self, inner, match, error=TransientError("boom"), times=None):
        self.inner, self.match, self.error, self.times = inner, match, error, times
        self.failures = 0

    def _check(self, role, kwargs):
        if self.match(role, kwargs) and (self.times is None or self.failures < self.times):
            self.failures += 1
            raise self.error

    def structured(self, *, role, **kwargs):
        self._check(role, kwargs)
        return self.inner.structured(role=role, **kwargs)

    def text(self, *, role, **kwargs):
        self._check(role, kwargs)
        return self.inner.text(role=role, **kwargs)

    @property
    def usage(self):
        return self.inner.usage


def worker_for(part):
    return lambda role, kw: role == "worker" and f"Aspect {part} of" in kw["prompt"]


def test_happy_path_runs_workers_in_parallel_and_passes_judge():
    llm = ScriptedLLM(judge_scores=(5,))
    out = run_pipeline("Explain vector databases", llm, FAST)
    assert out.status == "ok"
    assert [r.subtask_id for r in sorted(out.results, key=lambda r: r.subtask_id)] == ["part-1", "part-2", "part-3"]
    assert llm.calls.count("writer") == 1 and llm.calls.count("judge") == 1
    assert out.report.startswith("# Report")


def test_judge_follow_up_triggers_more_research_then_rewrite():
    llm = ScriptedLLM(judge_scores=(3, 5))
    out = run_pipeline("Explain vector databases", llm, FAST)
    assert out.status == "ok"
    follow_ups = [r for r in out.results if r.round == 1]
    assert [r.subtask_id for r in follow_ups] == ["followup-1-0"]
    assert llm.calls.count("writer") == 2
    assert "draft 2" in out.report


def test_transient_worker_error_is_retried():
    llm = FlakyLLM(ScriptedLLM(judge_scores=(5,)), worker_for(2), times=1)
    out = run_pipeline("task", llm, FAST)
    part2 = next(r for r in out.results if r.subtask_id == "part-2")
    assert out.status == "ok"
    assert part2.status == "ok" and part2.attempts == 2


def test_one_broken_worker_degrades_but_does_not_fail_the_run():
    llm = FlakyLLM(ScriptedLLM(judge_scores=(5,)), worker_for(2))
    out = run_pipeline("task", llm, FAST)
    part2 = next(r for r in out.results if r.subtask_id == "part-2")
    assert out.status == "degraded"
    assert part2.status == "failed" and part2.attempts == 3
    assert out.report  # the writer still produced a report from the other two


def test_too_many_failed_workers_stops_before_writing():
    inner = ScriptedLLM()
    llm = FlakyLLM(inner, lambda role, kw: role == "worker")
    out = run_pipeline("task", llm, FAST)
    assert out.status == "failed"
    assert "writer" not in inner.calls
    assert len(out.results) == 3


def test_permanent_errors_are_not_retried():
    llm = FlakyLLM(ScriptedLLM(judge_scores=(5,)), worker_for(1), error=ValueError("bad request"))
    out = run_pipeline("task", llm, FAST)
    part1 = next(r for r in out.results if r.subtask_id == "part-1")
    assert part1.attempts == 1 and "bad request" in part1.error


def test_planner_failure_falls_back_to_single_subtask():
    llm = FlakyLLM(ScriptedLLM(judge_scores=(5,)), lambda role, kw: role == "planner")
    out = run_pipeline("Research topic X", llm, FAST)
    assert out.status == "degraded"
    assert [r.subtask_id for r in out.results] == ["task"]


def test_revision_budget_is_enforced():
    llm = ScriptedLLM(judge_scores=(2, 2, 2, 2, 2), follow_up=False)
    out = run_pipeline("task", llm, replace(FAST, max_rounds=2))
    assert out.status == "below_threshold"
    assert llm.calls.count("writer") == 3  # first draft + 2 revisions


def test_writer_transient_error_uses_langgraph_retry_policy():
    llm = FlakyLLM(ScriptedLLM(judge_scores=(5,)), lambda role, kw: role == "writer", times=1)
    out = run_pipeline("task", llm, FAST)
    assert out.status == "ok" and llm.failures == 1


def test_writer_permanent_error_fails_run_but_keeps_partial_results():
    llm = FlakyLLM(ScriptedLLM(), lambda role, kw: role == "writer", error=ValueError("context too long"))
    out = run_pipeline("task", llm, FAST)
    assert out.status == "failed"
    assert "context too long" in out.error
    assert len(out.results) == 3


def test_judge_failure_returns_unjudged_report():
    llm = FlakyLLM(ScriptedLLM(), lambda role, kw: role == "judge")
    out = run_pipeline("task", llm, FAST)
    assert out.status == "unjudged" and out.report


def test_call_with_retries_backs_off_then_raises():
    calls, sleeps = [], []

    def always_fails():
        calls.append(1)
        raise TransientError("rate limited")

    with pytest.raises(RetriesExhausted) as info:
        call_with_retries(always_fails, RetrySettings(max_attempts=4, base_delay=1, max_delay=3), sleep=sleeps.append)
    assert len(calls) == 4 and info.value.attempts == 4
    assert len(sleeps) == 3 and all(0 <= s <= 3 for s in sleeps)
