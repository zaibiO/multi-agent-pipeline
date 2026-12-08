# Multi-Agent Research Pipeline (LangGraph)

A LangGraph pipeline in which several Claude agents turn a question into a reviewed research report:

**plan → research in parallel → write → judge → revise or research more → finish**

It is built to keep going when parts fail. Every worker failure is retried, isolated, recorded and reported. One bad API call never takes down the run.

```mermaid
flowchart TD
    S([task]) --> P[Planner<br/>splits the task into<br/>independent questions]
    P -->|Send x N| W1[Worker 1<br/>web search]
    P -->|Send x N| W2[Worker 2<br/>web search]
    P -->|Send x N| W3[Worker N<br/>web search]
    W1 & W2 & W3 --> G{Gate<br/>enough workers<br/>succeeded?}
    G -->|no| F([finish: failed])
    G -->|yes| WR[Writer<br/>report from findings only]
    WR --> J{Judge<br/>rubric scores 1-5}
    J -->|all scores pass| D([finish: ok])
    J -->|research gaps| FW[Follow-up workers] --> G
    J -->|writing issues| WR
    J -->|revision budget spent| B([finish: below_threshold])
```

## How it works

| Agent | Job | Output |
|---|---|---|
| **Planner** | Breaks the task into at most N self-contained research questions | `Plan` (structured output) |
| **Workers** | Run in parallel via LangGraph `Send`. Each answers one question with Claude's server-side web search | findings + source URLs |
| **Gate** | Counts successes in the latest batch and stops early if too few workers succeeded | status |
| **Writer** | Writes a Markdown report using *only* the findings, flagging any part that couldn't be researched | report |
| **Judge** | Scores coverage, grounding, clarity and honesty from 1 to 5, gives concrete feedback, and lists missing research | `JudgeVerdict` (structured output) |

The judge does not decide pass or fail. **Code does**: every criterion must reach the threshold, which defaults to 4. When it doesn't, the judge's `follow_up_questions` send new workers to fill the gaps; otherwise its feedback goes back to the writer. A revision budget caps the loop.

## Failure handling

| Failure | What happens |
|---|---|
| Rate limit, overload, 5xx, timeout, dropped connection | Retried with exponential backoff and full jitter, so parallel workers don't retry in lockstep |
| Bad request, auth error, unparseable output | **Not** retried, because the same call would fail the same way |
| A worker exhausts its retries | Recorded as `failed` with the error. Other workers carry on, and the writer states which part of the task is missing (`degraded`) |
| Most workers fail | The gate stops before writing, rather than producing a report from too little evidence (`failed`) |
| Planner fails | Falls back to researching the whole task as a single question (`degraded`) |
| Judge fails | The report is returned unreviewed (`unjudged`) |
| Writer hits a transient error | LangGraph's native `RetryPolicy` on the node retries it |
| Writer fails permanently | The run ends `failed`, but every worker result gathered so far is still returned |
| Judge never satisfied | Stops after `max_rounds` revisions (`below_threshold`) |
| Safety-classifier refusal | Server-side fallbacks retry the request on a fallback model inside the same call |

`--chaos 0.3` wraps the LLM in a fault injector that fails 30% of worker calls on purpose, so you can watch all of this happen.

## Quickstart

```bash
pip install -e ".[dev]"

# Offline demo with a scripted LLM and 40% injected failures (no API key needed)
python -m agent_pipeline --demo --chaos 0.4

# Real run (needs ANTHROPIC_API_KEY)
python -m agent_pipeline "Compare Postgres and ClickHouse for a 1 TB analytics workload" --out report.md --trace trace.json

# Cheaper: workers answer from model knowledge instead of searching the web
python -m agent_pipeline "Explain the CAP theorem with real-world examples" --no-web
```

Demo output, showing a retried worker, a worker that failed for good, and a judge-requested follow-up:

```
status: degraded   time: 0.02s

workers:
  round 0  part-1                 ok     attempts=2         6 ms  sources=1
  round 0  part-2                 ok     attempts=1         0 ms  sources=1
  round 0  part-3                 failed attempts=3        16 ms  error=injected failure in worker
  round 1  followup-1-0           ok     attempts=1         0 ms  sources=1

judge: coverage=5, grounding=5, clarity=5, honesty=5
```

Every run reports per-worker status, attempts and latency, judge scores, and token usage by agent role. `--trace` saves all of it as JSON.

## Design notes

- **Parallel fan-out with `Send`**: the planner decides how many workers to run. Their results merge into state through an `operator.add` reducer, and the gate runs once after the whole batch finishes.
- **Failures are data, not exceptions**: workers catch their own exhausted retries and return a `WorkerResult(status="failed")`. Graph state then records exactly what went wrong, and the writer is told about the gaps instead of quietly papering over them.
- **Two retry layers, on purpose**: nodes that can degrade (planner, workers, judge) use an in-node retry wrapper so they can fall back. The writer has no fallback, so it uses LangGraph's `RetryPolicy`. The SDK's own retries are disabled so attempts are counted in one place.
- **Partial results survive crashes**: the runner streams state with `stream_mode="values"`, so if a node raises, the last good state is still reported.
- **Model**: every agent uses `claude-opus-5-5` with `effort` tuned per role: `high` for planning, writing and judging, `medium` for workers.

## Project layout

```
agent_pipeline/
  graph.py        state, nodes, routing (the LangGraph)
  prompts.py      system prompt per agent
  schemas.py      Plan, JudgeVerdict, WorkerResult
  llm.py          Anthropic SDK calls, web search, token accounting
  reliability.py  error classification, retry/backoff, fault injector
  runner.py       runs the graph and keeps partial results
  fake.py         scripted offline LLM for tests and --demo
  cli.py
tests/            12 tests covering every failure path above
```

## Tests

```bash
pytest
```

The tests run offline against a scripted LLM, and cover: the happy path, judge follow-ups, transient retry, an isolated worker failure, mass worker failure, permanent errors not being retried, planner fallback, the revision budget, the writer's LangGraph retry, permanent writer failure, judge failure, and backoff timing.
