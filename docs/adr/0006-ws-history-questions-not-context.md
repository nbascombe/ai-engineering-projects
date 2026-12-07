# ADR 0006: `/ws` history stores questions and answers, not retrieved context

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `/ws` in `rag_chatbot/rag_api.py` (`MAX_HISTORY_TURNS`, `_turn`)

## Context

`/ws` used a persistent Gemini chat session. Each turn's prompt (the question plus 8 retrieved chunks) was stored in that session's history, so the retrieved context was re-sent on every later turn. Prompt tokens grew by about 2,000 per turn (4,919 on a third question, noticed in the guardrail work), so cumulative cost grew roughly quadratically with conversation length. This came up as Week 12's context window management lesson applied to my own code.

## Decision

Replace the chat object with a plain list of question/answer turns per connection. Each request sends `history + [current prompt]` through `generate_content_stream`.

- **Store the bare question and the answer,** never the retrieved context, which is rebuilt for each question and sent for the current turn only.
- **Cap history at 10 turns** (`MAX_HISTORY_TURNS`), a sliding window.
- **Clear history when `validate_output` fails,** matching the old chat-reset behaviour.
- **Retrieve for a follow-up in two parts:** the current question's top 8 chunks plus the previous question's top 3, merged and deduplicated with the current question's chunks first. This was added after testing showed the first version broke follow-ups.

## Evidence

Same three questions, one connection, prompt tokens:

| Turn | Before | After |
|---|---|---|
| 1. What is a tiebreak? | 2,082 | 2,082 |
| 2. How long is a medical time-out? | 4,420 | 2,285 |
| 3. How often do players change ends during a tie-break game? | 6,485 | 2,388 |
| Total | 12,987 | 6,755 (48% less) |

Per-turn growth went from about 2,000 to about 100 to 200 tokens. Latency is not used as evidence: turn 1 had an identical prompt but took 2.1s before and 1.5s after.

**The follow-up regression and its fix** (different questions, same connection each time):

| Turn | First attempt (concatenated query) | Final fix (separate retrieval, merged) | Extra |
|---|---|---|---|
| 1. How long is a medical time-out? | 2,004 | 2,004 | 0 |
| 2. Is that the same in doubles? | 1,704 (refused) | 2,200 (answered) | +496 |
| 3. What colour is a tennis ball? | 2,530 | 3,132 | +602 |
| Total | 6,238 | 7,336 | +1,098 (+18%) |

- **Why the first fix failed.** The combined query was dominated by "doubles", so all 8 chunks were about doubles and the time-out rule lost. I didn't print the query to confirm it was live, but the chunks and the refusal fit.
- **Why the final fix works.** The previous question's own top 3 includes the time-out rule at rank 1. The model then correctly said the rules don't state a doubles difference.
- **Guardrail reset verified** with a printed turn count: 0 after a hijack prompt, 1 after the next plain question. The old method of comparing prompt tokens could no longer show this, since retained history adds only about 250 tokens.

## Tradeoffs accepted

- **The model no longer sees earlier retrieved chunks,** only earlier questions and answers. A follow-up that depends on a detail from an earlier chunk, not from the earlier answer, can fail if that chunk isn't in the previous question's top 3.
- **A topic switch still pays for the previous question's chunks.** Turn 3 above spent about 600 tokens on irrelevant doubles content, though the answer stayed correct.
- **The +18% is against the first-attempt run,** not against the original chat design, and the two tables use different questions, so they aren't directly comparable.
- **A sliding window forgets completely.** `MAX_HISTORY_TURNS` of 10 was not exercised.
- **`thinking_tokens` is `None` on every `/ws` row,** so `/ws` totals may understate real cost. I haven't found out why `/output` reports it and `/ws` doesn't.
- **`/ws` still has no fallback, limiter or cache.** An API error ends the connection.
- **One three-turn conversation, one run each.** The 48% applies to this conversation and grows with length.

## Alternatives considered

| Alternative | Why not (now) |
|---|---|
| **Keep the chat object** | Re-sends retrieved context and gives me no control over trimming. |
| **Larger context window** | Treats the symptom: you still pay for those tokens on every call. |
| **Summarise old turns** | Keeps the gist but adds an LLM call against a 5 requests/minute limit and can distort details. Not tried. |
| **Selective retrieval of past turns** | Suits long, topic-jumping conversations. Overkill for a 10-turn window. Not tried. |
| **LLM rewrite of a follow-up into a standalone question** | The most robust fix for follow-ups, but an extra call per turn. Not built. |
| **Add previous-question chunks only when the new question looks like a follow-up** | Would avoid the topic-switch cost with no extra call, but it's a heuristic. Not built. |
| **Concatenate the two questions into one retrieval query** | Tried first. Failed (see above). |

## What would change my mind

- **Long conversations where earlier details matter.** Move to summarising turns that leave the window.
- **Frequent topic switching.** Add follow-up detection or an LLM rewrite to stop paying for irrelevant chunks.
- **Quota headroom.** The rewrite call becomes affordable and replaces the merge heuristic.
- **Fallback on `/ws`.** The plain-list history makes replaying it into a backup model straightforward, which the chat object didn't.

## Consequences

- A longer conversation (10+ turns) should be run to show the growth curve, not just three points, and `MAX_HISTORY_TURNS` should be exercised by temporarily setting it to 1.
- `/ws` is not covered by the load simulation (ADR 0005), which exercised `/output` and `/jobs` only. The fake client implements the calls `/ws` now makes (`generate_content_stream` and async embedding), but I have not run `/ws` against it.