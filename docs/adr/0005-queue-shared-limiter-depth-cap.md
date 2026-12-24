# ADR 0005: Queue LLM calls with a shared rate limiter and a depth cap

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `POST /jobs`, `GET /jobs/{id}`, `rag_chatbot/worker_tasks.py`

## Context

LLM calls ran inside the request handler, so a burst of requests all hit a rate-limited API at once (5 per minute per model, about 20 per day on the free tier). More workers cannot fix that: workers cap how many calls run at once, not how often they start. At about 3s per call, one unlimited worker would make about 20 calls a minute, 4x the limit. I also wanted to know what actually breaks with 100 simultaneous users, and a test in which nothing fails would prove nothing.

## Decision

Add `/jobs` next to the streaming `/output`, which is unchanged.

- **Queue:** `POST /jobs` returns a job ID in about 0.03 to 0.05s. An RQ worker does retrieval, then the same primary/backup chain, guardrail and cache rules as `/output`. Clients poll `GET /jobs/{id}`.
- **Shared limiter:** `wait_for_slot()` is a Redis counter per model per 60s window, shared across workers, waiting up to 90s so a job waits for the next window instead of falling back at once.
- **Backpressure:** a depth cap (`MAX_QUEUE_DEPTH`, default 10, 50 was used for runs A to C) returns `503` with `Retry-After`. The depth check and the enqueue run inside one `asyncio.Lock`.
- **Reliability settings:** `Retry(max=2, interval=[15, 45])`, `result_ttl=3600`, `job_timeout=300`, and cache hits bypass the queue.
- **Sizing:** workers = rate x latency (5/min x 3s is 0.25, so 1 worker). Depth = rate x tolerable wait, minus one for the job already running.

## Evidence

All load results are against a fake Gemini that enforces the same 5/min per model, so the limiter, fallback chain, guardrail and queue stay in the path.

| | No queue | 1 worker | 10 workers | 1 worker, cap 10 |
|---|---|---|---|---|
| Accepted | 100 | 73 | 100 | 11 |
| Real answers (primary / backup) | 10 (5 / 5) | 73 (73 / 0) | 100 (61 / 39) | 11 (11 / 0) |
| Degraded answers | 90 | 0 | 0 | 0 |
| Throughput (real answers/min) | n/a | 5.4 | 8.3 | 5.4 |
| Wall clock until the last answer | 7.0s | 809s | 720s | 121.5s |
| Median latency of real answers* | 3.7s | 387s | 335s | 61s |

*Time from request to answer. In a burst this is roughly half the wall clock, so it mostly reflects how many jobs were admitted. The no-queue figure covers the 10 real answers only; including the 90 degraded ones gives 1.2s. The 1-worker column is the second run, since the first lost 12 requests to a client connection limit.

- **Without the queue,** 90 of 100 users got the degraded message while HTTP errors were 0%.
- **One worker ran at the limiter's rate** with no 429s and all primary answers, but a median wait of 6.4 minutes.
- **Ten workers bought nothing on the primary** (about 5.1 jobs/min). 39 jobs waited out the 90s limiter timeout and ran on the backup, which has its own limiter. Total throughput rose only because of that.
- **The cap was soft under a burst** (54, 59, 73 and 100 accepted across four runs) until the lock. Then 100 simultaneous requests accepted exactly 50. With cap 10, 11 were accepted and finished in 121.5s, matching the sizing formula to within one limiter window.
- **Other measurements:** a cached repeat returns in 0.011s. With the limiter at 2/min, three jobs finished at 11.7s, 13.7s and 37.0s. A failing job retried at 15s and 45s before ending `failed`. A system-prompt-leak attack via `/jobs` was caught by the guardrail and the client got only a safe message.
- **My prediction for ten workers was wrong.** I had treated the primary's limiter as the whole system, and forgot the backup's.
- MAX_QUEUE_DEPTH default changed from 50 to 10. A no-worker check with the default accepted exactly 10 of 100 and rejected 90 (D_default_check_20261204_174645.json).

## Tradeoffs accepted

- **No streaming on `/jobs`.** Clients poll and the answer arrives all at once.
- **Long waits at the default cap.** At depth 50 the last job waited about 13.5 minutes, too long for chat.
  *Update (December 2026): the default is now 10, sized with the formula under Decision, "Sizing" (run D).*
- **Workers sit idle while waiting for a limiter slot.**
- **The limiter is a fixed window,** so a burst can briefly allow up to about 2x the rate across a boundary. Waiting jobs race on `INCR`, so order isn't first-in-first-out.
- **Retry has limits.** It doesn't help a daily-quota 429, and each retry re-embeds the question.
- **Misleading notice.** Rate-limit spillover to the backup says the primary is "unavailable".
- **`SimpleWorker` on macOS** has no crash isolation or hard timeouts.
- **Job status `finished`** doesn't mean a good answer: stale answers and guardrail refusals also finish, so clients must read `tier` and the answer text.

## Alternatives considered

| Alternative | Why not |
|---|---|
| **No queue, rely on the fallback chain** | Measured: 90% degraded answers behind a 0% HTTP error rate. |
| **More workers** | Measured: no throughput gain on the primary, and 39% of users pushed to the weaker model. |
| **Stream tokens through the worker (pub/sub)** | Extra plumbing. I kept `/output` streaming and made `/jobs` the non-streaming path. Not tried. |
| **No depth cap, or a large one** | Accepts work that will not finish in a reasonable time. |
| **Sliding-window or token-bucket limiter** | Would avoid the boundary burst. Not built. |
| **Pay for higher limits** | Out of scope for a free-tier project, and not tested. |

## What would change my mind

- **A higher rate limit.** Workers matter once rate x latency exceeds 1 (for example 600 RPM at 3s needs about 30 in flight). Then more workers would help.
- **A steady, low arrival rate.** The queue rarely fills, and the limiter alone paces calls.
- **A need to stream queued answers.** Then publish tokens from the worker through a Redis stream.
- **Several API processes.** The `asyncio.Lock` cap is exact only within one process, so it would need an atomic Redis check (for example a Lua script).
- **Real-API validation disagreeing with the fake.** The fake's latency, 8s tail and embedding delay are my assumptions.

## Consequences

- Default set to 10 from the measured run D. Runs B and C used 50. The sizing formula gives about 9 to 10 for a 2-minute wait, and cap 10 measured 121.5s.
- Tier counts, not HTTP status, are the metric for any further load test.
- Not tested: a steady arrival rate, repeats of the 10-worker run (so no variance), the backup saturating (`AllTiersFailed`, retries, failed jobs under load), and several workers against the real API.
- If I rebuilt this, I would make waiting fair (a ticket queue instead of racing on `INCR`) and make a limiter timeout send overflow to the backup deliberately, with its own notice.

## Scaling to 10,000 users (back-of-envelope, not measured)

Assumptions (mine): 10% of users active, one question each per 5 minutes, 40% cache hit rate, 3s per call, free-tier limits (5 RPM per model, two models).

- Demand: 10,000 x 10% = 1,000 active users, so 200 questions/min, so 120 model calls/min after the cache.
- Workers in flight: 120 x 3 / 60 = 6, which is easy.
- Capacity: 5 RPM primary + 5 RPM backup = 10 RPM, so about 8% of calls get a real answer.
- The backlog grows by about 110 jobs per minute. A depth cap sized for a 2-minute wait at 10 RPM is about 19, and it fills in under 10 seconds, so most requests get a 503.

**What breaks first is the provider's rate limit,** long before the cache, Redis or the queue. No worker count raises it. The levers:
1. A paid quota. At about 120 RPM the same load needs 6 workers, and a 2-minute wait would allow a depth of about 239.
2. A higher cache hit rate (semantic caching).
3. Per-user rate limits.
4. More providers, each with its own limit, at lower answer quality (run C showed this).

Secondary limits: the lock works within one uvicorn process only (use an atomic Redis check, for example a Lua script on `LLEN` plus enqueue), waiting jobs race on `INCR` so order isn't first-in-first-out, and Redis is a single point of failure.