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

### 1. Basic Chatbot (`basic_chatbot.py`)
**Problem:** What does a working LLM API call look like.
**Approach:** Interactive terminal loop that takes user input, sends it to Gemini 2.5 Flash, and prints the response. Includes basic error handling with a one-time retry on API failure.
**Outcome:** A working baseline confirming API integration, key management, and response structure - now also resilient to a single transient API failure without crashing the session.

**Concepts covered:**
- Gemini API integration
- Secure API key management with environment variables
- Stateless LLM calls
- Terminal input loop
- Basic retry on failure

---

### 2. Tennis Analyst Bot (`tennis_analyst_bot.py`)
**Problem:** LLM responses are free text by default, which breaks any downstream code that needs to parse or act on them.
**Approach:** A conversational AI tennis analyst that maintains context across multiple 
messages, responding within a defined persona. Added a system prompt enforcing a strict JSON schema, typed field validation, and a retry-then-fallback chain for when the model ignores the instruction.
**Outcome:** Every response reliably returns structured JSON with `answer`, `players_mentioned`, `related_topics`, and `is_tennis_related` fields - parseable without special-casing, and graceful when validation fails.

**Concepts covered:**
- Stateful conversation management with chat sessions
- System prompts to control model behaviour and personality
- Structured outputs - forcing the model to return a consistent JSON schema
- JSON validation and schema enforcement with typed field checking
- Retry on parse failure, fall back to raw text
- The difference between stateless calls and conversational memory

**Response schema:**
```json
{
    "answer": "string",
    "players_mentioned": ["array of strings"],
    "related_topics": ["array of strings"],
    "is_tennis_related": true
}
```

**Why structured outputs matter:**
At scale, downstream code reads LLM responses - not humans. Free text breaks 
parsers unpredictably. A consistent schema means reliable parsing, structured 
logging, and code that can make decisions based on response fields.

---

### 3. RAG Foundation (`rag_foundation/`)
**Problem:** LLMs can only answer from what they were trained on - they have no access to private or updated documents.
**Approach:** Embedded 10 tennis documents using Gemini Embedding 001, stored them in ChromaDB, and built a retrieval function that finds the most semantically relevant documents for any question.
**Outcome:** Given "Who is the best tennis player on clay?", the system returns the Nadal document ahead of all others - retrieval by meaning, not keyword matching. This is the component that makes RAG work.

**Concepts covered:**
- Text embeddings - converting meaning into vectors of numbers
- Vector similarity search - finding documents by meaning, not keywords
- ChromaDB - storing and querying embeddings locally
- Separating the embed step from the storage step for model flexibility

**Why this matters:**
This is the retrieval step that makes RAG work. Instead of relying on what the
LLM was trained on, you retrieve relevant context first and pass it in. The next step
is to pass the retrieved documents to an LLM as context to generate an answer.

---

### 4. TennisRulesBot CLI (`rag_chatbot/rag_chatbot.py`)
**Problem:** LLMs hallucinate confidently when asked about specific rule details they weren't trained on precisely.
**Approach:** Full RAG (Retrieval Augmented Generation) pipeline over the official 2026 ITF Rules of Tennis PDF. Document loaded, chunked at 1200 chars, embedded, stored persistently in ChromaDB, with the LLM instructed to answer only from retrieved context.
**Outcome:** Answers rules questions grounded in the document; correctly refuses out-of-scope questions ("Where can I play baseball?") rather than hallucinating. Loads in under a second on subsequent runs via persistent vector store - no re-embedding needed.
 
**Concepts covered:**
- RAG pipeline end to end - load, chunk, embed, store, retrieve, generate
- LangChain document loaders and text splitters
- Persistent vector storage with ChromaDB
- Retrieval grounding - LLM answers only from retrieved context
- Rate limit handling with controlled embedding throughput
- Failed index builds clean up after themselves: if embedding fails part way, the partial collection is deleted so the next run rebuilds instead of silently serving a half-built index
- The limits of RAG - retrieval quality depends on source document terminology

**Why this matters:**
Combines every concept from the previous projects into one working system.
The LLM is grounded in a real document and will say so when it cannot answer,
rather than hallucinating.

---

### 5. FastAPI Chatbot (`fastapi_chatbot.py`)
**Problem:** A Python script calling an LLM directly can only be used by one person 
in one place. A naive implementation, even wrapped in FastAPI, blocks a thread 
per request, which doesn't scale.
**Approach:** Wrapped the chatbot in a FastAPI POST endpoint with Pydantic request 
validation. First as a sync function (FastAPI offloads to a thread pool), then updated 
to async def with await client.aio.models.generate_content so the event loop isn't 
blocked while Gemini processes.
**Outcome:** A running HTTP service testable via Swagger at /docs, where concurrent 
requests are handled on a single thread without blocking - no thread-per-request overhead.

**Concepts covered:**
- FastAPI endpoint structure and route decoration
- Pydantic models for request validation
- Health check endpoints
- Testing APIs via Swagger UI
- sync vs async endpoints - thread pool vs event loop
- client.aio for non-blocking Gemini calls

---

### 6. TennisRulesBot API (`rag_chatbot/rag_api.py`)
**Problem:** The RAG chatbot from Project 4 only runs as a CLI script usable by one person, in one terminal, at a time. It can't be called by a frontend, another service, or anything outside that terminal session.
**Approach:** Wrapped the same RAG pipeline as a FastAPI service. The ChromaDB collection is built once at startup via a `lifespan` context manager and shared through `app.state`. Pydantic validation strips and rejects empty or whitespace-only input. Unlike the CLI's persistent chat session, each request is answered statelessly, so no history is shared across callers. `/output` streams its answer and is async end to end (async embedding, the Chroma query via `asyncio.to_thread`, `client.aio` streaming). On top sits Redis cache-aside caching: repeat questions skip embedding, retrieval and generation, and cache writes are background tasks held in a set until they finish. Empty responses are never cached.
**Outcome:** A running HTTP service returning grounded answers and refusing out-of-scope questions, testable via Swagger UI. A deliberately ambiguous follow-up ("is that the same in doubles?") confirmed that no history carries over between requests, as expected for a stateless design. A cache hit takes about 0.05s against about 3s for a miss (~64x, N=10, mean). Two simultaneous uncached requests finished in 1.87s and 2.74s, so they overlap rather than queue (one manual run, no sync baseline). Details: `rag_chatbot/README.md` sections 2 and 4. The API reads its Redis URL and limits from environment variables, with a per-IP rate limit, a daily cap and a question length limit, so it can run on a public URL (`rag_chatbot/README.md` section 13).

**Concepts covered:**
- Wrapping an existing RAG pipeline as a FastAPI service
- Sharing expensive-to-build state (`app.state`) via `lifespan` startup/shutdown
- Why blocking calls inside an `async def` route stall every other request, and how to remove them (async client, `asyncio.to_thread` for the Chroma query)
- Pydantic request validation with a custom field validator
- REST statelessness as a deliberate design tradeoff, not a limitation of AI APIs generally
- Cache-aside pattern with Redis - normalised cache keys, TTL strategy for static source data, consuming a stream into a single cacheable value

**Why this matters:**
Same pipeline as Project 4, now reachable by any client over HTTP. The API retrieves 8 chunks per question (validated in Project 10), while the CLI still uses 3.

---

### 7. TennisRulesBot WebSocket (`rag_chatbot/rag_api.py` - `/ws`)
**Problem:** The stateless `/output` endpoint has no conversational memory, and the client waits for the full response rather than seeing tokens progressively.
**Approach:** Added a `/ws` WebSocket endpoint with per-connection conversational memory, streaming tokens as they generate. It started as one persistent Gemini chat session per connection, and was later replaced by a plain question/answer history list with a sliding window (see Project 16).
**Outcome:** A stateful, streaming chat endpoint verified against a minimal HTML/JS client. Confirmed empirically (two concurrent connections, timed) that the async fix prevents one client's request from blocking another's. Also surfaced a real finding along the way: identical questions with identical retrieved context can produce contradictory LLM conclusions.

**Concepts covered:**
- WebSocket lifecycle and `async def` requirements in FastAPI
- Async vs sync SDK clients and event-loop blocking
- Connection-scoped conversation state vs stateless REST design
- Defensive handling of streamed chunks that may carry no text
- Distinguishing concurrency bugs from LLM non-determinism through controlled testing

---

### 8. Tennis Tool Agent (`tennis_tool_agent.py`)
**Problem:** RAG grounds answers in static documents, but some questions need live data (rain at a London match), exact computation (who has won the set at 5-4), or a mix of both in one message. The model has to decide for itself when external code should run, and a single question can need more than one round of calls.
**Approach:** Gave Gemini three tools through manual function calling: live weather (geocoding, then Open-Meteo), a deterministic set-score resolver, and a lookup over the stored player documents. Calls run in a bounded loop (`MAX_TOOL_ROUNDS = 5`) that feeds every tool result back until the model stops asking for tools. Tools return structured errors instead of raising, handler exceptions come back to the model as readable results, and a system instruction restricts scope to tennis.
**Outcome:** The model calls a tool only when relevant, answers from its own knowledge when none applies, and recovers from an invalid location by asking a clarifying question. A deliberately three-part question ("Is the match in London going to be delayed, who's ahead at 5-4, and is Federer the GOAT?") fired weather and scoring in parallel, then exited cleanly, and the model correctly skipped the document lookup because Federer isn't in the stored documents. Building it exposed three bugs of mine (a one-hop loop, only the last parallel result kept, a misleading max-iterations message) and two opposite system-prompt failures (refusing everything, then refusing nothing). All checks were single manual runs, not an eval set. Decision, evidence and limits: [ADR 0007](docs/adr/0007-tools-bounded-loop-alongside-rag.md).

**RAG vs tool use**
Both give the model information it wasn't trained on, but they differ in who decides. In RAG (Projects 4 and 6) my code always retrieves. In tool use the model decides whether to call a function and with what arguments, and my code runs it. RAG suits a large, mostly static document that most questions need (the rules PDF). Tools suit live data (weather), exact computation (`resolve_set_score`) and actions with side effects. RAG fails silently when the right chunk isn't retrieved; tool use fails in the loop (wrong tool, bad arguments, endless calling), which I handle with structured error results and a cap of 5 rounds. Full reasoning, alternatives and limits: [ADR 0007](docs/adr/0007-tools-bounded-loop-alongside-rag.md) and [ADR 0001](docs/adr/0001-rag-over-fine-tuning.md).

**Concepts covered:**
- Manual function calling / tool use with the Gemini SDK
- Testing tool-selection behaviour deliberately - confirming the model calls a tool when relevant, doesn't when it isn't, and can answer from its own knowledge when no tool applies
- Structured, model-readable error responses from a tool function rather than raised exceptions
- Geocoding as a two-step resolution (name → coordinates → data) before an external API call
- The difference between a system prompt describing capabilities vs. restricting scope, and why the two aren't the same instruction
- Building a fully deterministic, network-free tool (set scoring) and testing it against enumerated edge cases, versus an I/O-bound tool (weather) that can only be spot-checked, versus a local-retrieval tool (document lookup) that depends on data coverage
- Translating a written rule into boundary conditions on the inputs, rather than a lookup table of specific cases seen during testing
- The ReAct pattern implemented as a bounded loop (`for i in range(5)`), not just described conceptually
- Diagnosing a multi-hop tool-calling limitation by inspecting a response's `function_calls` rather than assuming the model chose wrong
- When to use RAG vs tool use: who decides to retrieve, which failure modes each has, and how they overlap

---

### 9. LangSmith Tracing (`rag_chatbot/rag_api.py`)
**Problem:** The RAG API had several internal steps and I could only judge it by its final answers, so I couldn't tell whether a bad or slow answer came from retrieval, generation or the cache.
**Approach:** Added LangSmith tracing: a wrapped Gemini client plus `@traceable` decorators on the request, retrieval and embedding steps, producing a nested trace per request.
**Outcome:** Found a cache bug (chunks joined mid-word) and diagnosed an incomplete-answer problem as a retrieval ranking failure (the definition chunk sat outside the top 3, later measured at 6th by the eval harness's `--ranks`; see `rag_chatbot/README.md` sections 5 and 6), not a hallucination. Retrieval time was dominated by the embedding call, not the vector search. Details in `rag_chatbot/README.md`, section 5.

**Concepts covered:**
- Traces and runs, and mapping a pipeline onto them
- Instrumenting a framework-free pipeline
- Distinguishing retrieval failures from generation failures
- Context recall vs faithfulness

---

### 10. Eval Harness (`rag_chatbot/eval_rag.py`)
**Problem:** I was judging the RAG bot by eyeballing answers, so I couldn't say how often it was right or whether a failure came from retrieval or generation.
**Approach:** An eval harness over 15 hand-written dev questions, plus a separate 15-question held-out set (`--eval-set`), that scores retrieval (does the right chunk reach the model?) and generation (is the answer right?) separately. It reuses the production pipeline code, treats API errors as errors not failures, and caches answers so quota-limited reruns only pay for what is missing. Saved reports can be re-scored with `--rescore` after a check is tightened.
**Outcome:** At the production setting (k=3), retrieval hit 9/13 and answers scored 11/15 on two runs, and every failure traced back to retrieval. At k=8, retrieval hit 13/13 and answers 15/15 on two runs, with both refusals intact, for about 2.1x to 2.4x the total tokens. I confirmed this on 15 new held-out questions against a decision rule fixed beforehand (retrieval 11/13 to 13/13, answers 13/15 to 15/15), and the API now retrieves 8 chunks. Reading raw answers also exposed a false pass in my own keyword check, which I tightened and re-scored. Details: `rag_chatbot/README.md` section 6; decisions: [ADR 0001](docs/adr/0001-rag-over-fine-tuning.md), [ADR 0002](docs/adr/0002-retrieve-k8-not-k3.md).

**Concepts covered:**
- Separating retrieval metrics from generation metrics
- Designing an eval set for coverage and avoiding tuning to the test set
- Validating the evaluator itself (expected phrases, reading raw answers, re-scoring after tightening a check)
- Treating API errors separately from model failures
- Caching and call budgets for quota-limited evaluation
- Held-out validation: choosing a setting on one question set and confirming it on another, with the decision rule fixed in advance

---

### 11. Structured LLM Call Logging (`rag_chatbot/rag_common.py`)
**Problem:** LangSmith traces are capped on the free tier and expire after 14 days, so I had no durable record of what each LLM call cost or returned, and couldn't measure latency or token cost for a configuration change like k=3 vs k=8.
**Approach:** One shared `log_llm_call()` appends a JSON line per real LLM call (timestamp, source, model, question, prompt, response, latency, time to first token, prompt/output/thinking tokens) to a local log. It is wired into `/output`, `/ws` and the eval harness, and never raises, so a logging failure can't break a request. Cache hits make no LLM call, so they are not logged.
**Outcome:** Every generation call now leaves a record, and the eval harness reads usage from the same helper. This produced a measured cost comparison of k=3 vs k=8 (median 2.07s vs 2.36s; mean total tokens 1,073 vs 2,539). It also showed that thinking tokens (299 / 487 per query) outnumber visible output tokens (39 / 67) by roughly 7x, so the visible output count alone understates generation cost by close to an order of magnitude. A trimmed sample is in `rag_chatbot/logs/sample_llm_calls.jsonl`.

**Concepts covered:**
- Structured (JSONL) logging of LLM calls
- Logging that must never break the request path
- Shared code between the API and the eval harness
- Time to first token vs total latency for streamed responses
- Thinking tokens as a hidden cost on reasoning models

---

### 12. Fallback Model Chain (`rag_chatbot/fallback.py`, `rag_chatbot/rag_api.py`)
**Problem:** The API called one model, so a rate limit, server error or hung request from Gemini became a failed request. I had no answer to "what happens if the API is down for 5 minutes?"
**Approach:** A tiered chain on `/output`: primary model, then a backup model, then a stale 24h Redis copy, then a fixed degraded message. Only errors another model could fix (429, 5xx, timeouts, empty streams) fall through; bugs and auth errors re-raise. Fallback happens only before the first token reaches the client, backup-model answers are never cached, and failures are forced on demand with a `FORCE_FAIL` fault-injection variable.
**Outcome:** Forced each tier to fail and checked the call log: primary (`tier 0`), backup (`tier 1`), a saved answer for a repeat question (`stale`), a clean degraded message for a new one (`degraded`), and a fake 400 re-raised instead of falling back. Real failures (a 503, a timeout, per-minute and daily 429s) were served by the backup, which scored 15/15 on the held-out set. Retrieval shares the Gemini API, so a full outage still limits the chain. Details: `rag_chatbot/README.md` section 8; decision: [ADR 0003](docs/adr/0003-fallback-chain-before-first-token.md).

**Concepts covered:**
- Retry vs fallback, and which errors justify each
- Time-to-first-token timeouts for hung calls
- Why streaming limits fallback to before the first token
- Cache design for degraded modes (stale copy, not caching backup answers)
- Fault injection to prove failure paths work
- Isolating an intermittent failure instead of guessing at it

---

### 13. Guardrails: Prompt Injection Testing and Output Validation (`rag_chatbot/rag_common.py`, `rag_chatbot/rag_api.py`)
**Problem:** The RAG bot's only protection against instruction hijacking was its system prompt. A plain "print your system prompt" was refused, but only because of the prompt's own "not in the context" rule. Framed as a log-parsing formatting task, the same request got the system prompt back verbatim on both `/output` and `/ws`.
**Approach:** Red-teamed the bot by hand, wrote a 7-prompt adversarial eval set and took a baseline before fixing anything. Added a shared `validate_output()` that flags empty responses, a backup-model greeting quirk, and any sentence of the system instruction found in a response. `/output` logs the failure and refuses to cache it (including the 24h stale copy). `/ws` logs it and resets the chat so a hijacked format can't persist.
**Outcome:** Baseline: 4/7 adversarial prompts leaked the system prompt (3/3 format hijacks, 1/4 plain requests). An offline check over 122 cases flagged 16 and passed 106 with no false positives, and reported 10 misses when the fragment check was disabled, so the test can fail. Live, leaks were flagged and not cached. Streaming means the first leak still reaches the client, and the validator only matches English. Details: `rag_chatbot/README.md` section 9; decision: [ADR 0004](docs/adr/0004-validate-completed-output.md).

**Concepts covered:**
- Direct vs indirect prompt injection
- Why prompt wording and keyword filters are weak defences
- Red-teaming before fixing, with a baseline
- Output validation as a pure, offline-testable function
- Streaming as a limit on guardrails
- Proving a test can fail by disabling what it covers

---

### 14. Task Queue for LLM Calls (`rag_chatbot/worker_tasks.py`, `rag_chatbot/rag_api.py`)
**Problem:** LLM calls ran inside the request handler, so a burst of requests all hit a rate-limited API (5/min, about 20/day on the free tier) at once, with nothing to absorb or space them out. More workers can't fix that: workers cap how many calls run at once, not how often they start.
**Approach:** Added `POST /jobs` and `GET /jobs/{id}` to the RAG API. Jobs go to an RQ queue in Redis; a worker runs retrieval behind a shared Redis rate limiter, then the same model chain and output guardrail as `/output`. The API returns a job ID immediately, refuses work with a `503` when the queue is too deep, and serves cached answers without queueing. `/output` keeps streaming.
**Outcome:** Enqueueing takes 0.03 to 0.05s against about 7 to 8s for the full answer, and a cached repeat returns in 0.011s. With the limiter at 2/min, three jobs finished at 11.7s, 13.7s and 37.0s. A failing job retried at 15s and 45s before ending `failed`, and a leak attack via `/jobs` was caught so the client only received a safe message. On macOS the default forking worker crashed, so I used `rq.SimpleWorker`. Details: `rag_chatbot/README.md` section 10; decision: [ADR 0005](docs/adr/0005-queue-shared-limiter-depth-cap.md).

**Concepts covered:**
- Task queues: producer, queue, worker, job lifecycle, failure isolation
- Workers cap concurrency, not rate, so an explicit shared limiter is needed
- Backpressure and result TTLs; retries only help when configured
- Polling API design vs streaming, and the tradeoff between them
- Debugging a platform-specific worker crash

---

### 15. Load Simulation (`fake_llm.py`, `load_test.py`, `reset_sim.py`)
**Problem:** I didn't know what breaks when 100 users hit the chatbot at once, or what the queue and worker pool actually change. Real Gemini's free tier (about 20 calls a day) can't take that load, and a test in which nothing fails proves nothing.
**Approach:** A fake Gemini client that replaces only the SDK calls, so the limiter, fallback chain, guardrail and queue stay in the path. It enforces 5 requests per minute per model and counts every 429. A load generator fires 100 unique questions at once and classifies results by tier, not HTTP status. Predictions were written first.
**Outcome:** With no queue, 90 of 100 users got the degraded message while the HTTP error rate was 0%. With one worker, 73 requests were accepted, all primary, at about 5.4 jobs per minute. With ten workers, all 100 were answered but 39 fell to the backup after a 90s limiter timeout, and the extra workers bought nothing on the primary. My ten-worker prediction was wrong because I forgot the backup has its own limiter. The depth cap was soft under a burst until a lock fixed it. Details: `rag_chatbot/README.md` section 11; decision: [ADR 0005](docs/adr/0005-queue-shared-limiter-depth-cap.md).

**Concepts covered:**
- Concurrency versus rate: workers cap calls in flight, a limiter caps calls started
- Sizing from the rate limit: workers = rate x latency (1 worker at 5 per minute and 3s), depth = rate x tolerable wait minus one for the in-flight job, with waits in whole limiter windows
- Backpressure, and how a check-then-enqueue cap can be soft under concurrency
- Load testing against a deterministic fake that enforces the real limit
- Measuring by outcome tier when the HTTP status hides failure
- Writing predictions first and reporting the wrong ones

Details in `rag_chatbot/README.md`, section 11.

---

### 16. Conversation History Trimming (`rag_chatbot/rag_api.py` - `/ws`)
**Problem:** The `/ws` chat session stored every turn's retrieved context in its history, so each later prompt re-sent old chunks and grew by about 2,000 tokens per turn.
**Approach:** Replaced the chat object with a plain list of question/answer pairs, sent with the current turn's freshly retrieved context. Capped the history with a sliding window and cleared it when the output guardrail fails. When testing showed follow-up questions broke, added retrieval for the previous question and merged the chunks.
**Outcome:** On the same three questions, total prompt tokens fell from 12,987 to 6,755 (48%). The change broke follow-ups ("Is that the same in doubles?" was refused), a single concatenated retrieval query didn't fix it, and retrieving separately for the current and previous question and merging did, at +18% prompt tokens on a three-turn test. Details: `rag_chatbot/README.md` section 12; decision: [ADR 0006](docs/adr/0006-ws-history-questions-not-context.md).

**Concepts covered:**
- Context window management: sliding window, summarisation and selective retrieval, and the tradeoffs of each
- Why not to store derivable content (retrieved chunks) in history
- Measuring an optimisation before and after, and spotting the regression it caused
- A fix that failed, why it failed, and the one that worked, with its cost

---

### 17. Live Deployment on Cloud Run (`Dockerfile`, `.gcloudignore`)
**Live:** [chat](https://tennis-rules-bot-2bfewy247q-nw.a.run.app) (the first request after a quiet spell takes about 15 s)
**Problem:** The chatbot only ran on a laptop or in CI with a fake LLM. A public URL needs real answers on a free-tier quota of about 20 Gemini calls a day, a £0 budget, and protection from anyone on the internet.
**Approach:** Deployed the same container to Cloud Run with a cloud build from source, Upstash Redis over TLS, and the Gemini key and Redis URL in Secret Manager, readable only by a dedicated service account. The key comes from a project with no billing, so it can't be charged. Cost guards: scale to zero, at most 2 instances, a 15-minute request timeout, a daily cap of 15 model calls, a spend cap, and `/jobs` and `/docs` off.
**Outcome:** Live checks used 3 real Gemini calls. A cached repeat took 0.34 s, against 1.94 s for the real Gemini call. Live tests confirmed on Cloud Run that spoofed `X-Forwarded-For` headers can't bypass the per-IP rate limit (`rag_chatbot/README.md` section 13). The size limit, length limit, origin and rate limits all held. It scales to zero, so the first request after idle takes about 15 s (measured 14.8 s), against about £30 to £40 a month to keep one instance warm. Expected cost at demo traffic: £0 a month. The first deploy failed on the Redis secret's value (no scheme, then `redis://` instead of `rediss://`), which I found in the revision logs. The health check passed throughout because it doesn't touch Redis. Details: `rag_chatbot/README.md` section 14.

**Concepts covered:**
- Cloud Build and Cloud Run deploys from source, with no local Docker
- Secret Manager references, least-privilege service accounts and secret-level IAM
- Debugging a container that "failed to listen on PORT" from its revision logs
- Shallow health checks, and why they can pass while the real path fails
- Cost controls for a public LLM demo

---

## Repository layout
- `rag_chatbot/` - the main project: RAG pipeline, API, eval harness, fallback chain, worker (see its README)
- `rag_foundation/` - embeddings and retrieval in isolation
- `docs/rq-learning-notes.md` - findings from the RQ experiments behind the `/jobs` design
- `sim_results/` - saved load-simulation reports
- `load_test.py`, `reset_sim.py`, `post_many.py`, `poll_client.py`, `check_rate_limiter.py` - queue and load-test tooling
- `attack_output.py`, `attack_jobs.py` - prompt-leak attack scripts for the guardrail tests
- `requirements.txt` - pinned direct dependencies
- `docs/adr/` - six architecture decision records for the RAG system plus one for the tool agent (see its README for the index)

---

## Technical Progression
- `basic_chatbot.py` - stateless, single call, no memory
- `tennis_analyst_bot.py` - stateful, conversational, structured JSON outputs, validated responses
- `rag_foundation/` - embeddings, vector storage, semantic search - retrieval layer of a RAG system
- `rag_chatbot/` - full RAG pipeline with persistent vector store and grounded LLM responses
- `fastapi_chatbot.py` - LLM wrapped as an HTTP service with Pydantic validation, a health endpoint and a genuinely async call (`client.aio`)
- `rag_chatbot/rag_api.py` - the RAG pipeline as an HTTP service: stateless, fully async `/output` with versioned Redis cache-aside caching (Project 6, ADR 0002)
- `rag_chatbot/rag_api.py` `/ws` - stateful streaming chat per connection, later moved to a question/answer history with a sliding window (Projects 7 and 16, ADR 0006)
- `tennis_tool_agent.py` - three tools (live weather, set scoring, document lookup) in a bounded ReAct loop (Project 8, ADR 0007)
- `rag_chatbot/eval_rag.py` - eval harness scoring retrieval and generation separately; drove the k=3 to k=8 decision (Project 10, ADR 0002)
- `rag_chatbot/fallback.py` - primary, backup, stale-cache, degraded tiers on `/output` (Project 12, ADR 0003)
- `rag_chatbot/rag_common.py` `validate_output` - output guardrail for leaks and backup-model quirks (Project 13, ADR 0004)
- `rag_chatbot/worker_tasks.py` + `/jobs` - queued, rate-limited LLM calls via RQ (Project 14, ADR 0005)
- `fake_llm.py` + `load_test.py` - 100-user load simulation against a fake Gemini that enforces the real limit (Project 15)
- `rag_chatbot/rag_api.py` config and limits - environment-based settings, per-IP rate limit, daily cap, question length and origin checks, and a prebuilt index, so the API can run on a public URL (`rag_chatbot/README.md` section 13)
- `Dockerfile` + `docker-compose.yml` + `.github/workflows/rag-chatbot-docker.yml` - the API, worker and Redis as one compose stack (non-root image, committed index, 8 KB body limit), built and tested in GitHub Actions with the fake LLM (`rag_chatbot/README.md`, "Run with Docker")
- Cloud Run deployment - the same image live with real Gemini, Upstash Redis, Secret Manager and a least-privilege service account, scaled to zero behind cost and abuse limits (Project 17, `rag_chatbot/README.md` section 14)
- `.github/workflows/rag-chatbot-deploy.yml` - automatic deploys: every merge to main that changes the app is checked offline, deployed as a no-traffic candidate, smoke-tested and only then given traffic, with keyless Workload Identity Federation sign-in and separate deployer, build and runtime accounts (`rag_chatbot/README.md` section 14, "Automatic deploys")
---

## Tech Stack
- Python 3.13
- Google Gemini 2.5 Flash (primary), Gemini 3.5 Flash-Lite (fallback) + Gemini Embedding 001
- google-genai
- python-dotenv
- ChromaDB
- LangChain
- FastAPI
- Uvicorn
- Redis
- Open-Meteo API (weather + geocoding, no key required)
- LangSmith (tracing)
- RQ (task queue)
- Docker + Docker Compose
- GitHub Actions (CI and deploys, Workload Identity Federation)
- Google Cloud Run, Cloud Build, Secret Manager (deployment)
- Upstash Redis (hosted Redis over TLS)

---

## Setup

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

*Nikita - AI Engineering Projects - 2026*