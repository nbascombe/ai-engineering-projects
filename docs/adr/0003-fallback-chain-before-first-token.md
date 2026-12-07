# ADR 0003: Tiered fallback on `/output`, only before the first token

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `rag_chatbot/fallback.py`, `/output` in `rag_chatbot/rag_api.py`

## Context

`/output` called a single model, so a 429, a 5xx or a hung request from Gemini became a failed request for the user. The free tier allows 5 requests/minute and about 20/day on the primary model, so quota errors are the likely real-world trigger, not just rare outages. The endpoint streams, which limits what recovery is possible: once a token has reached the client it can't be retracted. I had no answer to "what happens if the API is down for 5 minutes?"

## Decision

Try a chain of tiers in order: primary (`gemini-2.5-flash`), backup (`gemini-3.5-flash-lite`), a 24-hour stale Redis copy of a previous answer, then a fixed "service degraded" message.

- **Fall back only on errors another model could fix:** 429, 500, 502, 503, 504, timeouts and empty streams. 400 (my bug) and 401/403 (the same key fails on every tier) re-raise.
- **Fall back only before the first text chunk.** A 10s time-to-first-token timeout catches hung calls. After the first token the stream is committed to that tier. A mid-stream failure ends the stream, is logged and is not cached.
- **Cache only complete primary-tier answers.** Each is written twice: the normal 6000s entry and the 24h stale copy. Backup answers are never cached, so the next request retries the primary.
- **Label degraded answers.** Backup and stale answers carry a notice. A retrieval failure (it uses the same API) goes straight to the stale tier.

## Evidence

- **Forced each tier** with `FORCE_FAIL` and checked the call log: normal gives `tier 0`; a forced primary failure gives a correct backup answer with a notice (`tier 1`); both failing gives a saved answer for a repeat question (`stale`) and a clean degraded message for a new one (`degraded`); a fake 400 re-raised instead of falling back; a 0.001s timeout degraded cleanly.
- **Real failures were handled too.** A genuine `503` was answered by the backup. In a run of 15 questions sent every 3 seconds, 5 fell back and all 5 returned an answer (1 primary timeout, 1 per-minute 429, 3 daily-quota 429s).
- **The backup is acceptable.** `gemini-3.5-flash-lite` scored 15/15 on the held-out set at k=8 with both refusals holding, meeting the bar I set before the run (at least 13/15 and both refusals).
- **Timeout headroom is thin but acceptable.** Primary time to first token had a median of 2.7s and a max of 7.7s over 16 successful calls, about 1.3x headroom against the 10s timeout.
- **At a 100-user burst the chain hides failure rather than preventing it.** With no queue, 90 of 100 users got the degraded message while the HTTP error rate was 0%, because degraded answers return `200` (ADR 0005).

## Tradeoffs accepted

- **Streaming limits recovery.** A failure after the first token can't fall back, and a non-fallback error part way through breaks the stream (`curl: (18)`) instead of returning a clean 500, because the 200 header is already sent.
- **Retrieval shares the Gemini API,** so an outage that takes down generation will probably take down retrieval too. The chain protects generation. The stale cache only helps questions already asked within 24h.
- **Worst case about 20s** if both tiers hang before the degraded message.
- **No circuit breaker.** After a daily-quota 429 (retry about 20 hours) every request still calls the primary first.
- **Backup quirks.** The backup sometimes opens with "Hello! I am TennisRulesBot." (2 of 15 held-out answers). The validator flags it, so it is not shown as a clean answer.
- **Degraded status is invisible to HTTP metrics.** Tier counts are the honest measure.

## Alternatives considered

| Alternative | Why not |
|---|---|
| **Single model, no fallback** | A quota error or a 503 becomes a failed request. This is the problem being solved. |
| **Retry the same model** | Doesn't help a daily-quota 429, and 429 shouldn't be retried straight away. Not built, so a transient 5xx currently goes straight to the backup. |
| **Switch model after the first token** | Would splice two different answers together. |
| **Buffer the whole response, then validate and retry** | Would allow full recovery, but removes the streaming UX. Kept as the option for deployments where that matters. |
| **Fall back on every error** | Hides bugs and bad keys, since a 400 or 401 fails identically on every tier. |
| **Cache backup answers** | Freezes the weaker answer as if it were the primary's for the whole TTL. |

## What would change my mind

- **A paid tier or higher quotas.** Quota errors stop being the main trigger, and a short retry on the same model before falling back would make more sense than falling back immediately.
- **Fallback rate in real use.** If unforced requests fell back often, I'd tune `TTFT_TIMEOUT_S` or add per-tier timeouts and a circuit breaker.
- **Streaming not needed.** Buffering would allow retrying a failed attempt properly.
- **Backup quality regressing** on a fresh question set. Both sets have been inspected, so the 15/15 shows it is acceptable, not equivalent.

## Consequences

- Every request path needs the tier recorded in the log, and clients and dashboards must read `tier`, not status codes.
- `/ws` has no fallback. Its history is now a plain list, so replaying it into a backup model would be straightforward (ADR 0006).
- Two forced-failover tier-1 timeouts were not reproduced, so their cause is unconfirmed.