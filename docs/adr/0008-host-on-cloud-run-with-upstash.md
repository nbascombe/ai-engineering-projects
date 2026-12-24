# ADR 0008: Host on Cloud Run with Upstash Redis, with a reduced public surface

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** the Cloud Run service `tennis-rules-bot` (`europe-west2`), `Dockerfile`, `.gcloudignore`, Upstash Redis, the public limits in `rag_chatbot/rag_api.py`. How changes reach this service is ADR 0009.

## Context

The containerised stack only ran on a laptop or in CI with the fake LLM. A public demo needed real Gemini answers on a free-tier quota of about 20 calls a day, a £0 budget, and protection from anyone on the internet using that quota up. Docker can't run on the development Mac, so the image had to be built elsewhere. The app needs Redis for its cache, rate limits and daily cap, and the queue-depth cap uses an in-process lock, so the API must run as a single process per instance.

## Decision

- **Host on Cloud Run,** built from source (`gcloud run deploy --source .`), so Cloud Build produces the `linux/amd64` image from the same Dockerfile CI tests. Scale to zero, at most 2 instances of 1 vCPU and 1 GiB, a 15-minute request timeout (900 s).
- **Use Upstash Redis** (free tier, TLS, `rediss://`) instead of Memorystore.
- **Run less in public than locally.** `/jobs` and `/docs` are off and no worker is deployed. Real answers are limited to 10 requests a minute per IP and 15 cache-missed questions a day in total. `ALLOWED_ORIGINS` lists the service's own URLs.
- **Keep secrets out of the image and the bill.** The Gemini key and the Redis URL are Secret Manager references, readable only by the runtime account `tennis-bot-run`. The key belongs to a project with no billing, so it can't be charged, and the project has a spend cap.

## Evidence

All from the live service, December 2026 (`rag_chatbot/README.md` section 14).

- **It works within the quota.** Every live check behaved as designed using 3 real Gemini calls. A cache miss took 1.94 s and the repeat 0.34 s from the cache, with one model call in the logs. The background cache write completed even though Cloud Run throttles CPU after a response.
- **The limits hold on the public URL.** 12 quick cached requests gave ten `200`s then `429` with `Retry-After: 60`. Eleven requests with different fake `X-Forwarded-For` values shared one counter and the 11th got `429`; the Redis key held the real client IP. A 9 KB POST got `413`, a 600-character question `422`. `/docs`, `/openapi.json`, `/redoc` and `/jobs` returned `404`. A WebSocket from another origin or with no origin got `403`.
- **Secrets stay out of the logs.** The startup line shows the Redis host and port, no password. Call lines carry token counts, lengths and the question, not the prompt or the answer.
- **Cold start is the price of scaling to zero.** After 26 minutes at zero instances, the first `/health` took 14.8 s: 13.3 s for container start and Python imports, 0.8 s to load the index. Warm afterwards: `/health` 0.11 s, a cached question 0.29 s.
- **A health check that skips Redis hides Redis failures.** The first deploy failed twice on the Redis secret's value (no valid scheme, then `redis://` instead of `rediss://`), and `/health` passed throughout. The revision logs showed both causes.
- **Cost:** expected £0 a month at demo traffic, with Cloud Run well inside its free tier. This is the expected bill, not a measured one.
- **Not measured:** the latency Upstash adds over a local Redis. The live cached answer (0.29 to 0.34 s) is slower than the local benchmark (about 0.05 s, section 4), but the live figure includes the network path from my machine to Cloud Run, so Upstash's share is unknown.

## Tradeoffs accepted

- **A leaked system prompt can still stream to the user** before the validator flags it. The live adversarial check confirmed it: flagged and not cached, but it reached the client (ADR 0004).
- **The daily cap is global.** One user can use all 15 questions, and everyone else gets the cap message until midnight UTC. On the chat page every question counts, because `/ws` has no cache.
- **About 15 s cold start,** mostly container start and imports. Lazy imports are the next thing to try and haven't been measured.
- **`/health` doesn't check Redis,** so a bad Redis secret passes the health check and only shows up on the first real question.
- **The limits key on the last `X-Forwarded-For` entry,** confirmed on Cloud Run. A different proxy chain (a load balancer in front) could change which entry is right.
- **The 413 relies on `Content-Length`,** so a chunked upload without one gets past it. The origin check only stops browsers, so the rate limit does the real work.
- **Logged questions may contain personal data.**
- **Abandoned WebSocket tabs cost money until the timeout.** An open WebSocket keeps the instance billed, which is why the timeout is 15 minutes rather than the 60-minute maximum; longer chats have to reconnect.

## Alternatives considered

None of these was tried. The reasons are reasoning, not measurements, except where section 14 is cited.

| Alternative | Why not (now) |
|---|---|
| **A VM (Compute Engine)** | Always on, so it costs money at idle, and I'd patch the OS and run the process myself. Scale to zero matters more for a demo with little traffic. |
| **GKE** | Cluster management for one container; far more operational work than the problem needs. |
| **App Engine** | Would also scale to zero, but Cloud Run runs the same Docker image CI already tests, with no platform-specific configuration. |
| **Render or Fly.io** | Plausible for a container, but Secret Manager and per-account IAM were part of what I wanted to learn, and free tiers I'd depend on can change. |
| **Keep one instance warm** (min instances 1) | Removes the cold start, but section 14 estimates about £30 to £40 a month, against a £0 budget. |
| **Memorystore instead of Upstash** | No free tier, and it needs a VPC connector (section 14). |
| **Deploy the worker and `/jobs`** | A second always-running process against the same 15-a-day cap, for a path whose evidence is already the load simulation (ADR 0005). |
| **60-minute request timeout** | Longer chats without reconnecting, but abandoned WebSocket tabs would keep instances billed four times longer (section 14). |

## What would change my mind

- **Real traffic.** Beyond demo volume, the daily cap would need to be per user, and a warm instance (or lazy imports) would be worth paying for to remove the cold start.
- **A latency-sensitive use.** If Redis round trips showed up in measured latency, I'd measure Upstash against a Redis in the same region before moving.
- **Secrets or tools in the prompt.** Then the first-leak exposure matters, and every path would need buffer-and-check (ADR 0004), not just `/jobs`.
- **A need for `/jobs` in public.** Then deploy the worker, and revisit the single-process lock behind the depth cap (ADR 0005). `/jobs` also skips the per-IP limit and the daily cap today, so both would have to be added before it went public.
- **A different proxy in front of Cloud Run.** The client-IP rule would need re-testing before trusting the rate limit.

## Consequences

- Upstash needs `rediss://` (TLS); `redis://` connects and is then dropped.
- `/health` should check Redis, so a bad secret fails the health check and the deploy smoke test (ADR 0009). Open.
- Lazy imports are the next cold-start experiment. Unmeasured.
- The deploy commands are under "Deploy to Cloud Run" in `rag_chatbot/README.md`; ongoing deploys go through the pipeline in ADR 0009.
