# AI Engineering Projects

Production-style LLM systems, built and measured end to end. The main one is live.

I'm a software engineer with 8+ years building real-time trading tools for traders at a global investment bank, now building with LLMs.

## Start here: TennisRulesBot

**Live:** https://tennis-rules-bot-2bfewy247q-nw.a.run.app. Try "What is a tiebreak?". The first question after idle can take about 15s; after 15 questions a day it shows a daily-limit message until midnight UTC.

TennisRulesBot is a RAG (retrieval-augmented generation) chatbot for the official ITF Rules of Tennis. **Problem:** LLMs answer precise rules questions confidently and wrongly, and this had to run publicly on about 20 free Gemini calls a day and a £0 budget. **Approach:** it finds the relevant rulebook passages and answers only from them, refusing anything they don't cover. **Outcome:** live, with the measured results below.

- **LLM evaluation:** 15/15 answers on a 15-question held-out set after raising retrieval from 3 to 8 chunks (from 13/15), for 2.1x the tokens - [section 6](rag_chatbot/README.md#6-evaluation---eval-harness-for-tennisrulesbot)
- **Prompt-injection guardrails:** 4 of 7 attack prompts leaked the system prompt at baseline; an output validator now flags every leak in a 122-case offline check (0 misses, 0 false alarms) - [section 9](rag_chatbot/README.md#9-guardrails---system-prompt-leak-testing-and-output-validation)
- **100 simultaneous users** (against a fake Gemini that enforces the real rate limit): with no queue, 90 got a degraded answer behind a 0% HTTP error rate; a one-worker queue with a depth cap of 10 accepted 11, answered all 11 on the primary model within about 2 minutes, and turned the other 89 away with a 503 within 2 seconds - [section 11](rag_chatbot/README.md#11-load-simulation---100-simultaneous-users-with-and-without-the-queue)
- **220s from merge to live**, and a deliberately broken build never took traffic - [section 14](rag_chatbot/README.md#automatic-deploys)

**Stack:** Python 3.13 · Gemini 2.5 Flash · ChromaDB · FastAPI · Redis + RQ · Docker · Cloud Run · GitHub Actions. **More:** [full write-up](rag_chatbot/README.md) · [design decisions (ADRs)](docs/adr/README.md)

**Also:** a tool-calling agent (live weather, set scoring, document lookup) in a bounded ReAct loop - [Project 8](#8-tennis-tool-agent-tennis_tool_agentpy)

**Biggest lesson:** I predicted ten workers would add no throughput. They did, but only by pushing 39 of 100 users onto the weaker backup model, because I'd modelled one rate limit instead of two - [if I rebuilt it from scratch](docs/adr/README.md#if-i-rebuilt-it-from-scratch)

---

## Projects

Numbered in the order I built them, grouped by what they are.

| # | Project | What it shows | ADR |
|---|---|---|---|
| 1 | [Basic Chatbot](#1-basic-chatbot-basic_chatbotpy) | A stateless LLM call with a retry |  |
| 2 | [Tennis Analyst Bot](#2-tennis-analyst-bot-tennis_analyst_botpy) | Stateful chat with validated structured JSON output |  |
| 3 | [RAG Foundation](#3-rag-foundation-rag_foundation) | Embeddings, vector storage and semantic search |  |
| 4 | [TennisRulesBot CLI](#4-tennisrulesbot-cli-rag_chatbotrag_chatbotpy) | A full RAG pipeline with a persistent vector store | [0001](docs/adr/0001-rag-over-fine-tuning.md) |
| 5 | [FastAPI Chatbot](#5-fastapi-chatbot-fastapi_chatbotpy) | An LLM behind an async HTTP endpoint with Pydantic validation |  |
| 6 | [TennisRulesBot API](#6-tennisrulesbot-api-rag_chatbotrag_apipy) | Async `/output` with versioned Redis caching, environment-based config and public-URL limits | [0002](docs/adr/0002-retrieve-k8-not-k3.md) |
| 7 | [TennisRulesBot WebSocket](#7-tennisrulesbot-websocket-rag_chatbotrag_apipy---ws) | Streaming chat with per-connection history |  |
| 8 | [Tennis Tool Agent](#8-tennis-tool-agent-tennis_tool_agentpy) | Three tools (live weather, set scoring, document lookup) in a bounded ReAct loop | [0007](docs/adr/0007-tools-bounded-loop-alongside-rag.md) |
| 9 | [LangSmith Tracing](#9-langsmith-tracing-rag_chatbotrag_apipy) | Tracing that separates retrieval failures from generation failures |  |
| 10 | [Eval Harness](#10-eval-harness-rag_chatboteval_ragpy) | Retrieval and generation scored separately; drove the k=3 to k=8 decision | [0002](docs/adr/0002-retrieve-k8-not-k3.md) |
| 11 | [Structured LLM Call Logging](#11-structured-llm-call-logging-rag_chatbotrag_commonpy) | A JSONL record of every LLM call: latency, tokens, tier and guardrail result |  |
| 12 | [Fallback Model Chain](#12-fallback-model-chain-rag_chatbotfallbackpy-rag_chatbotrag_apipy) | Primary, backup, stale-cache and degraded tiers | [0003](docs/adr/0003-fallback-chain-before-first-token.md) |
| 13 | [Guardrails](#13-guardrails-prompt-injection-testing-and-output-validation-rag_chatbotrag_commonpy-rag_chatbotrag_apipy) | Prompt-injection red-teaming and output validation | [0004](docs/adr/0004-validate-completed-output.md) |
| 14 | [Task Queue](#14-task-queue-for-llm-calls-rag_chatbotworker_taskspy-rag_chatbotrag_apipy) | Queued, rate-limited LLM calls with RQ | [0005](docs/adr/0005-queue-shared-limiter-depth-cap.md) |
| 15 | [Load Simulation](#15-load-simulation-fake_llmpy-load_testpy-reset_simpy) | 100 users against a fake Gemini that enforces the real rate limit | [0005](docs/adr/0005-queue-shared-limiter-depth-cap.md) |
| 16 | [Conversation History Trimming](#16-conversation-history-trimming-rag_chatbotrag_apipy---ws) | A sliding-window history that doesn't store retrieved context | [0006](docs/adr/0006-ws-history-questions-not-context.md) |
| 17 | [Live Deployment on Cloud Run](#17-live-deployment-on-cloud-run-dockerfile-gcloudignore) | A Docker stack tested in CI, live on Cloud Run, deployed automatically without a stored key | [0008](docs/adr/0008-host-on-cloud-run-with-upstash.md), [0009](docs/adr/0009-keyless-no-traffic-deploys.md) |

### TennisRulesBot

The main project. Each entry is a summary: the full Problem, Approach, Outcome and limits are in the linked section of [`rag_chatbot/README.md`](rag_chatbot/README.md).

#### 4. TennisRulesBot CLI (`rag_chatbot/rag_chatbot.py`)
**Problem:** LLMs answer precise rules questions confidently and wrongly.
**Outcome:** A full RAG pipeline over the 2026 ITF Rules of Tennis PDF (1,200-character chunks, persistent ChromaDB) that answers only from retrieved context and refuses out-of-scope questions. - [section 1](rag_chatbot/README.md#1-cli---rag_chatbotpy)

#### 6. TennisRulesBot API (`rag_chatbot/rag_api.py`)
**Problem:** The CLI serves one person in one terminal, and nothing else can call it.
**Outcome:** An async FastAPI service with Redis cache-aside caching (a hit takes about 0.05s against about 3s for a miss), ready for a public URL with a per-IP rate limit, a daily cap and a length limit. - [sections 2](rag_chatbot/README.md#2-api---rag_apipy), [4](rag_chatbot/README.md#4-caching---cache-aside-pattern-on-the-http-api-output-only-not-ws) and [13](rag_chatbot/README.md#13-preparing-for-a-public-deployment)

#### 7. TennisRulesBot WebSocket (`rag_chatbot/rag_api.py` - `/ws`)
**Problem:** `/output` has no conversational memory, and the client waits for the whole answer.
**Outcome:** A streaming `/ws` chat with per-connection history, timed with two concurrent connections to confirm one client never blocks another. Identical questions with identical retrieved context still produced contradictory conclusions. - [section 3](rag_chatbot/README.md#3-websocket---ws-endpoint-in-rag_apipy)

#### 9. LangSmith Tracing (`rag_chatbot/rag_api.py`)
**Problem:** I judged the pipeline only by its final answer, so I couldn't tell whether retrieval, generation or the cache caused a bad or slow one.
**Outcome:** Nested traces found a cache bug (chunks joined mid-word) and showed an incomplete answer was a retrieval ranking failure, not a hallucination. - [section 5](rag_chatbot/README.md#5-observability---langsmith-tracing-on-output)

#### 10. Eval Harness (`rag_chatbot/eval_rag.py`)
**Problem:** I was eyeballing answers, so I couldn't say how often the bot was right or whether a failure came from retrieval or generation.
**Outcome:** Retrieval and generation scored separately on 15 dev and 15 held-out questions. Every k=3 failure was a retrieval failure, and k=8 took held-out answers from 13/15 to 15/15 for about 2.1x the tokens. - [section 6](rag_chatbot/README.md#6-evaluation---eval-harness-for-tennisrulesbot), [ADR 0001](docs/adr/0001-rag-over-fine-tuning.md), [ADR 0002](docs/adr/0002-retrieve-k8-not-k3.md)

#### 11. Structured LLM Call Logging (`rag_chatbot/rag_common.py`)
**Problem:** LangSmith's free tier caps and expires traces, so there was no durable record of what each call cost or returned.
**Outcome:** One JSON line per real LLM call. It measured k=3 against k=8 (mean total tokens 1,073 vs 2,539) and showed thinking tokens outnumber visible output by about 7x. - [sections 7](rag_chatbot/README.md#7-structured-logging---rag_commonlog_llm_call) and [6](rag_chatbot/README.md#6-evaluation---eval-harness-for-tennisrulesbot)

#### 12. Fallback Model Chain (`rag_chatbot/fallback.py`, `rag_chatbot/rag_api.py`)
**Problem:** With one model, any rate limit, server error or hung call became a failed request.
**Outcome:** Primary, backup, stale-cache and degraded tiers, each forced with `FORCE_FAIL` and checked in the log. Real 503, timeout and 429 errors were served by the backup, which scored 15/15 on the held-out set. - [section 8](rag_chatbot/README.md#8-reliability---fallback-model-chain-on-output), [ADR 0003](docs/adr/0003-fallback-chain-before-first-token.md)

#### 13. Guardrails: Prompt Injection Testing and Output Validation (`rag_chatbot/rag_common.py`, `rag_chatbot/rag_api.py`)
**Problem:** Reframed as a log-parsing task, a request for the system prompt got it back verbatim on `/output` and `/ws`.
**Outcome:** 4 of 7 attack prompts leaked at baseline. `validate_output` flagged 16 of 122 cases offline with no false positives or misses, and flagged answers are no longer cached. On streaming paths the first leak still reaches the client. - [section 9](rag_chatbot/README.md#9-guardrails---system-prompt-leak-testing-and-output-validation), [ADR 0004](docs/adr/0004-validate-completed-output.md)

#### 14. Task Queue for LLM Calls (`rag_chatbot/worker_tasks.py`, `rag_chatbot/rag_api.py`)
**Problem:** A burst of requests all hit a 5-per-minute API at once, and more workers alone can't raise the primary model's rate limit.
**Outcome:** `POST /jobs` returns a job ID in 0.03 to 0.05s, a shared Redis limiter spaces the model calls, and a depth cap returns `503` instead of accepting work that won't finish. - [section 10](rag_chatbot/README.md#10-task-queue---queued-llm-calls-with-rq-post-jobs-get-jobsid), [ADR 0005](docs/adr/0005-queue-shared-limiter-depth-cap.md)

#### 15. Load Simulation (`fake_llm.py`, `load_test.py`, `reset_sim.py`)
**Problem:** I didn't know what 100 simultaneous users would break, and the real free tier can't take that load.
**Outcome:** Against a fake Gemini that enforces the real limit: no queue gave 90 of 100 degraded answers behind a 0% HTTP error rate, one worker kept every accepted job on the primary, and ten workers answered all 100 but pushed 39 onto the backup. - [section 11](rag_chatbot/README.md#11-load-simulation---100-simultaneous-users-with-and-without-the-queue), [ADR 0005](docs/adr/0005-queue-shared-limiter-depth-cap.md)

#### 16. Conversation History Trimming (`rag_chatbot/rag_api.py` - `/ws`)
**Problem:** `/ws` stored every turn's retrieved chunks in its history, so each prompt grew by about 2,000 tokens a turn.
**Outcome:** A question/answer history with a sliding window cut prompt tokens over three turns from 12,987 to 6,755 (-48%). The follow-up regression it caused was fixed by also retrieving for the previous question (+18%). - [section 12](rag_chatbot/README.md#12-conversation-history---trimming-ws-context-growth), [ADR 0006](docs/adr/0006-ws-history-questions-not-context.md)

#### 17. Live Deployment on Cloud Run (`Dockerfile`, `.gcloudignore`)
**Problem:** The chatbot only ran on a laptop or in CI with a fake LLM.
**Outcome:** Live on Cloud Run with real Gemini, Upstash Redis and Secret Manager, at an expected £0 a month. Every merge that changes the app is deployed without a stored key as a no-traffic candidate, and smoke-tested before it gets traffic. - [section 14](rag_chatbot/README.md#14-deployment---cloud-run), [ADR 0008](docs/adr/0008-host-on-cloud-run-with-upstash.md), [ADR 0009](docs/adr/0009-keyless-no-traffic-deploys.md)

---

### Agents

#### 8. Tennis Tool Agent (`tennis_tool_agent.py`)
**Problem:** RAG grounds answers in static documents, but some questions need live data (rain at a London match), exact computation (who has won the set at 5-4), or a mix of both in one message. The model has to decide for itself when external code should run, and a single question can need more than one round of calls.
**Approach:** Gave Gemini three tools through manual function calling: live weather (geocoding, then Open-Meteo), a deterministic set-score resolver, and a lookup over the stored player documents. Calls run in a bounded loop (`MAX_TOOL_ROUNDS = 5`) that feeds every tool result back until the model stops asking for tools. Tools return structured errors instead of raising, handler exceptions come back to the model as readable results, and a system instruction restricts scope to tennis.
**Outcome:** The model calls a tool only when relevant, answers from its own knowledge when none applies, and recovers from an invalid location by asking a clarifying question. A deliberately three-part question ("Is the match in London going to be delayed, who's ahead at 5-4, and is Federer the GOAT?") fired weather and scoring in parallel, then exited cleanly, and the model correctly skipped the document lookup because Federer isn't in the stored documents. Building it exposed three bugs of mine (a one-hop loop, only the last parallel result kept, a misleading max-iterations message) and two opposite system-prompt failures (refusing everything, then refusing nothing). All checks were single manual runs, not an eval set. Decision, evidence and limits: [ADR 0007](docs/adr/0007-tools-bounded-loop-alongside-rag.md).

**RAG vs tool use**
Both give the model information it wasn't trained on, but they differ in who decides. In RAG (Projects 4 and 6) my code always retrieves. In tool use the model decides whether to call a function and with what arguments, and my code runs it. RAG suits a large, mostly static document that most questions need (the rules PDF). Tools suit live data (weather), exact computation (`resolve_set_score`) and actions with side effects. RAG fails silently when the right chunk isn't retrieved; tool use fails in the loop (wrong tool, bad arguments, endless calling), which I handle with structured error results and a cap of 5 rounds. Full reasoning, alternatives and limits: [ADR 0007](docs/adr/0007-tools-bounded-loop-alongside-rag.md) and [ADR 0001](docs/adr/0001-rag-over-fine-tuning.md).

**What I learned:**
- The ReAct pattern implemented as a bounded loop (`for i in range(5)`), not just described conceptually
- Testing tool-selection behaviour deliberately - confirming the model calls a tool when relevant, doesn't when it isn't, and can answer from its own knowledge when no tool applies
- Structured, model-readable error responses from a tool function rather than raised exceptions
- Diagnosing a multi-hop tool-calling limitation by inspecting a response's `function_calls` rather than assuming the model chose wrong

---

### Foundations

Smaller projects that built up the pieces TennisRulesBot uses.

#### 1. Basic Chatbot (`basic_chatbot.py`)
**Problem:** What does a working LLM API call look like?
**Outcome:** A terminal chat loop over Gemini 2.5 Flash, with the API key in an environment variable, that survives a single transient API failure with a one-time retry.

#### 2. Tennis Analyst Bot (`tennis_analyst_bot.py`)
**Problem:** LLM responses are free text by default, which breaks any downstream code that needs to parse or act on them.
**Outcome:** A stateful tennis-analyst chat whose every response is validated JSON (`answer`, `players_mentioned`, `related_topics`, `is_tennis_related`), with a retry and then a raw-text fallback when the model ignores the schema.

#### 3. RAG Foundation (`rag_foundation/`)
**Problem:** LLMs can only answer from what they were trained on - they have no access to private or updated documents.
**Outcome:** Ten tennis documents embedded with Gemini Embedding 001 and stored in ChromaDB. "Who is the best tennis player on clay?" returns the Nadal document first, by meaning rather than keywords. - [rag_foundation/README.md](rag_foundation/README.md)

#### 5. FastAPI Chatbot (`fastapi_chatbot.py`)
**Problem:** A Python script calling an LLM can only be used by one person in one place, and a naive FastAPI wrapper blocks a thread per request.
**Outcome:** A FastAPI POST endpoint with Pydantic validation, moved from a sync handler to `async def` with `client.aio`, so concurrent requests share one event loop instead of a thread each. Testable via Swagger at `/docs`.

---

## Testing

- **Docker CI** (`.github/workflows/rag-chatbot-docker.yml`): on pushes to `main` and pull requests that change the chatbot, the Docker files, `requirements.txt` or `load_test.py` (not Markdown-only changes), builds the image and runs the whole stack with the fake LLM and no secrets. It checks the container isn't root and holds no key, `/health`, the redirect to the chat page, a cache miss then hit, the 8 KB limit, a `/jobs` round trip through the worker, a load test, and that the committed index is unchanged.
- **`check_validator`**: an offline check of the output guardrail over 122 cases (saved eval answers plus attack fixtures), with no API calls. It runs before every deploy.
- **Eval harness** (`eval_rag.py`): 15 dev and 15 held-out questions, scoring retrieval and generation separately. `--retrieval-only` makes no generation calls; full runs use real Gemini quota, so they're run by hand, not in CI.

There is no unit-test suite yet (see below).

## What I'd do next

- Make `/health` check Redis, so the deploy smoke test would catch a bad Redis secret.
- Try lazy imports to cut the ~15s cold start, which is mostly Python imports (unmeasured).
- Write a fresh third eval set before any more tuning: both existing sets have been inspected.
- Build an MCP server over the existing Chroma index, so an MCP client can query the rules directly.
- Add unit tests for `resolve_set_score` and `validate_output`, run in CI on every pull request.

---

## Tech Stack
- Python 3.13
- Google Gemini 2.5 Flash (primary), Gemini 3.5 Flash-Lite (fallback) + Gemini Embedding 001
- ChromaDB
- LangChain
- FastAPI
- Redis
- Open-Meteo API (weather + geocoding, no key required)
- LangSmith (tracing)
- RQ (task queue)
- Docker + Docker Compose
- GitHub Actions (CI and deploys, Workload Identity Federation)
- Google Cloud Run, Cloud Build, Secret Manager (deployment)
- Upstash Redis (hosted Redis over TLS)

---

## Repository layout
- `rag_chatbot/` - TennisRulesBot: RAG pipeline, API, eval harness, fallback chain, guardrail and worker (see its README)
- `basic_chatbot.py`, `tennis_analyst_bot.py`, `fastapi_chatbot.py`, `tennis_tool_agent.py` - Projects 1, 2, 5 and 8
- `rag_foundation/` - embeddings and retrieval in isolation (Project 3)
- `Dockerfile`, `docker-compose.yml`, `.dockerignore`, `.gcloudignore` - the container stack, and what goes into the image and the Cloud Run upload
- `.github/workflows/rag-chatbot-docker.yml` - builds and tests the stack with the fake LLM on pull requests and pushes to `main`
- `.github/workflows/rag-chatbot-deploy.yml` - deploys to Cloud Run on every merge to main that changes the app
- `docs/adr/` - nine architecture decision records, eight for TennisRulesBot and one for the tool agent (see its README for the index)
- `docs/rq-learning-notes.md` - findings from the RQ experiments behind the `/jobs` design
- `sim_results/` - saved load-simulation reports
- `load_test.py`, `reset_sim.py`, `post_many.py`, `poll_client.py`, `check_rate_limiter.py` - queue and load-test tooling
- `attack_output.py`, `attack_jobs.py` - prompt-leak attack scripts for the guardrail tests
- `requirements.txt` - pinned direct dependencies

---

## Run it locally

### With Docker (no API key needed)

From the repo root, with Docker running:
```
FAKE_LLM=1 docker compose up --build
```
Then open http://localhost:8000/static/websocket_client.html. With `FAKE_LLM=1`, retrieval runs against the real committed index but the answer text comes from a fake client, so no API key is needed and nothing calls Gemini. For real answers, put `GOOGLE_API_KEY` in `.env` and leave out `FAKE_LLM=1`. Details: ["Run with Docker"](rag_chatbot/README.md#run-with-docker-whole-stack-one-command).

### Without Docker

1. Clone the repo
```
git clone https://github.com/nbascombe/ai-engineering-projects.git
```

2. Create and activate a virtual environment
```
python3.13 -m venv venv
source venv/bin/activate
```

3. Install dependencies
```
pip install -r requirements.txt
```

4. Install and start Redis (required for the API's cache): `brew install redis && brew services start redis`, or `docker run -p 6379:6379 redis`. Optional settings are read from environment variables (see the configuration table in `rag_chatbot/README.md`), e.g. `REDIS_URL` for a hosted Redis. The defaults work for local development.

5. Create a Google Gemini API key - get one at aistudio.google.com

6. Create a `.env` file in the root folder
```
GOOGLE_API_KEY=your-key-here
# Optional: LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=tennis-rules-bot
# Only if your LangSmith account is on the EU region:
LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com
```

7. Run a project (from the repo root)
```
python basic_chatbot.py
python tennis_analyst_bot.py
python -m rag_foundation.rag_foundation
python -m rag_chatbot.rag_chatbot
python tennis_tool_agent.py
```

FastAPI services (run on http://localhost:8000, Redis must be running for the RAG API):
```
uvicorn fastapi_chatbot:app --reload
uvicorn rag_chatbot.rag_api:app --reload
```
Test via the built-in docs UI at http://localhost:8000/docs, or the WebSocket client at http://localhost:8000/static/websocket_client.html.

Eval harness (retrieval only makes no generation calls; a full run uses free-tier quota):
```
python -m rag_chatbot.eval_rag --retrieval-only
python -m rag_chatbot.eval_rag --runs 1 --k 8 --no-cache --label k8_fresh
```

Full eval, queue and load-simulation commands (worker, `FORCE_FAIL`, held-out set, `--rescore`, fake LLM): `rag_chatbot/README.md`.

---

## License

The code is released under the [MIT License](LICENSE). The ITF Rules of Tennis PDF in `rag_chatbot/documents/`, and the rule text stored in the index in `rag_chatbot/chroma_db/`, belong to the International Tennis Federation and are not covered by this licence.

---

*Nikita - AI Engineering Projects - 2026*