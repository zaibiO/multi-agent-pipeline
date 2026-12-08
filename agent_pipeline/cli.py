"""Command line: `python -m agent_pipeline "your task"`."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

from agent_pipeline.graph import Settings
from agent_pipeline.reliability import ChaosLLM
from agent_pipeline.runner import PipelineOutput, run_pipeline


def print_summary(out: PipelineOutput) -> None:
    print("\n" + "=" * 72, file=sys.stderr)
    print(f"status: {out.status}   time: {out.seconds}s" + (f"   error: {out.error}" if out.error else ""), file=sys.stderr)
    print("\nworkers:", file=sys.stderr)
    for r in out.results:
        extra = f"  error={r.error}" if r.error else f"  sources={len(r.sources)}"
        print(f"  round {r.round}  {r.subtask_id:22s} {r.status:6s} attempts={r.attempts}  {r.duration_ms:8.0f} ms{extra}", file=sys.stderr)
    if out.verdict:
        scores = ", ".join(f"{s.criterion}={s.score}" for s in out.verdict.scores)
        print(f"\njudge: {scores}", file=sys.stderr)
    print("\ntokens by role:", file=sys.stderr)
    for role, row in out.usage.items():
        print(f"  {role:8s} calls={row['calls']:2d}  in={row['input_tokens']:7d}  out={row['output_tokens']:6d}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agent_pipeline", description="Plan -> parallel research -> write -> judge, with failure handling.")
    parser.add_argument("task", nargs="?", default="Compare the main approaches to long-term memory for LLM agents and when to use each.")
    parser.add_argument("--demo", action="store_true", help="run offline with a scripted LLM (no API key needed)")
    parser.add_argument("--chaos", type=float, default=0.0, help="fraction of worker calls to fail on purpose, e.g. 0.3")
    parser.add_argument("--no-web", action="store_true", help="workers answer from model knowledge, without web search")
    parser.add_argument("--max-subtasks", type=int, default=4)
    parser.add_argument("--threshold", type=int, default=4, help="minimum judge score (1-5) on every criterion")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=3, help="parallel workers (free models allow ~20 requests/minute)")
    parser.add_argument("--out", help="write the report to this Markdown file")
    parser.add_argument("--trace", help="write the full run (events, workers, verdict) to this JSON file")
    args = parser.parse_args(argv)

    settings = Settings(max_subtasks=args.max_subtasks, pass_threshold=args.threshold, max_rounds=args.max_rounds, web_search=not args.no_web)
    if args.demo:
        from agent_pipeline.fake import ScriptedLLM, fake_search

        llm, searcher = ScriptedLLM(), fake_search
        settings = replace(settings, retry=replace(settings.retry, base_delay=0.01))
    else:
        from agent_pipeline.llm import LLM
        from agent_pipeline.search import web_search

        llm, searcher = LLM(), web_search
        print(f"model: {llm.model}  fallbacks: {', '.join(llm.fallbacks) or 'none'}", file=sys.stderr)
    if args.chaos:
        llm = ChaosLLM(llm, args.chaos, seed=7)

    out = run_pipeline(args.task, llm, settings, args.concurrency, searcher)
    print(out.report or "(no report)")
    print_summary(out)
    if args.out:
        Path(args.out).write_text(out.report, encoding="utf-8")
    if args.trace:
        payload = asdict(out) | {
            "verdict": out.verdict.model_dump() if out.verdict else None,
            "results": [r.model_dump() for r in out.results],
        }
        Path(args.trace).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sys.exit(0 if out.status in ("ok", "degraded") else 1)
