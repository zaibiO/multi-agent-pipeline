# Multi-Agent Research Pipeline (LangGraph)

A LangGraph pipeline in which several LLM agents turn a question into a reviewed research report:

**plan → research in parallel → write → judge → revise or research more → finish**

It is built to keep going when parts fail. Every worker failure is retried, isolated, recorded and reported. One bad API call never takes down the run.

**It runs entirely for free**: agents use free LLMs on [OpenRouter](https://openrouter.ai), and workers search the web through DuckDuckGo, which needs no API key.

```mermaid
flowchart TD
    S([task]) --> P[Planner<br/>splits the task into<br/>independent questions]
    P -->|Send x N| W1[Worker 1<br/>web search + summarize]
    P -->|Send x N| W2[Worker 2<br/>web search + summarize]
    P -->|Send x N| W3[Worker N<br/>web search + summarize]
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
| **Planner** | Breaks the task into at most N self-contained research questions | `Plan` (validated JSON) |
| **Workers** | Run in parallel via LangGraph `Send`. Each searches DuckDuckGo for its question and summarizes the results | findings + source URLs |
| **Gate** | Counts successes in the latest batch and stops early if too few workers succeeded | status |
| **Writer** | Writes a Markdown report using *only* the findings, flagging any part that couldn't be researched | report |
| **Judge** | Scores coverage, grounding, clarity and honesty from 1 to 5, gives concrete feedback, and lists missing research | `JudgeVerdict` (validated JSON) |

The judge does not decide pass or fail. **Code does**: every criterion must reach the threshold, which defaults to 4. When it doesn't, the judge's `follow_up_questions` send new workers to fill the gaps; otherwise its feedback goes back to the writer. A revision budget caps the loop.

## Failure handling

| Failure | What happens |
|---|---|
| Rate limit (429), overload, 5xx, timeout, dropped connection | Retried with exponential backoff and full jitter, so parallel workers don't retry in lockstep |
| Free tier's **daily** quota used up (429 `per-day`) | **Not** retried, because it resets in hours; nodes fall back or fail fast with the reason in the trace |
| Free provider returns an empty reply | Treated as transient and retried |
| Main model busy or down | OpenRouter's `models` fallback list routes the request to the next free model |
| Bad request, auth error | **Not** retried, because the same call would fail the same way |
| Model returns invalid JSON | One automatic repair round with the validation error; then the call fails |
| Web search fails | Retried up to 3 times (free search engines fail about a third of the time). If it still fails, the worker carries on from the model's own knowledge and says so, and the error is logged in the trace |
| A worker exhausts its retries | Recorded as `failed` with the error. Other workers carry on, and the writer states which part of the task is missing (`degraded`) |
| Most workers fail | The gate stops before writing, rather than producing a report from too little evidence (`failed`) |
| Planner fails | Falls back to researching the whole task as a single question (`degraded`) |
| Judge fails | The report is returned unreviewed (`unjudged`) |
| Writer hits a transient error | LangGraph's native `RetryPolicy` on the node retries it |
| Writer fails permanently | The run ends `failed`, but every worker result gathered so far is still returned |
| Judge never satisfied | Stops after `max_rounds` revisions (`below_threshold`) |

`--chaos 0.3` wraps the LLM in a fault injector that fails 30% of worker calls on purpose, so you can watch all of this happen.

## Quickstart

```bash
pip install -e ".[dev]"

# Offline demo with a scripted LLM and 40% injected failures (no API key needed)
python -m agent_pipeline --demo --chaos 0.4
```

For real runs, get a free key at [openrouter.ai/keys](https://openrouter.ai/keys), then:

```bash
cp .env.example .env          # Windows: copy .env.example .env
# put your key in .env:  OPENROUTER_API_KEY=sk-or-v1-...

python -m agent_pipeline "Compare Postgres and ClickHouse for a 1 TB analytics workload" --out report.md --trace trace.json

# Without web search: workers answer from model knowledge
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

A live run with the free model (`"Compare SQLite and PostgreSQL for a small web app"`, 3 workers) finished `ok` in 92 seconds with 6 LLM calls. The judge scored coverage, grounding, clarity and honesty all 5/5, and the report listed which sections had web sources and which relied on model knowledge because search failed for those workers.

Every run reports per-worker status, attempts and latency, judge scores, and token usage by agent role. `--trace` saves all of it as JSON, including any search errors.

## Models

| Setting (`.env`) | Default |
|---|---|
| `OPENROUTER_MODEL` | `nvidia/nemotron-3.5-super-vl:free` |
| `OPENROUTER_FALLBACK_MODELS` | `google/gemma-4-31b-it:free,nvidia/nemotron-3-ultra-550b-a55b:free` |

Any model on [openrouter.ai/models?q=free](https://openrouter.ai/models?q=free) works; the free list changes over time, so update these if a model disappears. Free models allow roughly 20 requests a minute plus a small daily cap, which OpenRouter raises to 1,000 requests a day once you add $5 of credits. So parallelism defaults to 3 workers (`--concurrency`), per-minute limits are retried with backoff of up to 30 seconds, and the daily cap fails fast instead of retrying. One run makes about 6–15 LLM calls. If OpenRouter replies *"No endpoints found matching your data policy"*, allow free-model endpoints in your [OpenRouter privacy settings](https://openrouter.ai/settings/privacy).

## Design notes

- **Parallel fan-out with `Send`**: the planner decides how many workers to run. Their results merge into state through an `operator.add` reducer, and the gate runs once after the whole batch finishes.
- **Failures are data, not exceptions**: workers catch their own exhausted retries and return a `WorkerResult(status="failed")`. Graph state then records exactly what went wrong, and the writer is told about the gaps instead of quietly papering over them.
- **Two retry layers, on purpose**: nodes that can degrade (planner, workers, judge) use an in-node retry wrapper so they can fall back. The writer has no fallback, so it uses LangGraph's `RetryPolicy`. The SDK's own retries are disabled so attempts are counted in one place.
- **Search, then read**: workers fetch search results first and pass them to the model as context, so web research works with any model, with or without tool-calling support.
- **Model-agnostic JSON**: the schema goes in the prompt and replies are validated with Pydantic, with one repair round, so structured steps work the same on every free model.
- **Partial results survive crashes**: the runner streams state with `stream_mode="values"`, so if a node raises, the last good state is still reported.

## Project layout

```
agent_pipeline/
  graph.py        state, nodes, routing (the LangGraph)
  prompts.py      system prompt per agent
  schemas.py      Plan, JudgeVerdict, WorkerResult
  llm.py          OpenRouter client, model fallbacks, JSON validation, token accounting
  search.py       free DuckDuckGo web search
  reliability.py  error classification, retry/backoff, fault injector
  runner.py       runs the graph and keeps partial results
  fake.py         scripted offline LLM and search for tests and --demo
  cli.py
tests/            18 tests covering every failure path above
```

## Tests

```bash
pytest
```

The tests run offline against a scripted LLM and a fake search. They cover the happy path, judge follow-ups, transient retry, an isolated worker failure, mass worker failure, permanent errors not being retried, planner fallback, the revision budget, the writer's LangGraph retry, permanent writer failure, judge failure, search results becoming sources, search retries, a search outage, daily-quota errors not being retried, JSON repair with model fallbacks, empty provider replies, and backoff timing.
