# ADR 0002: Retrieve 8 chunks per question (k=8), not 3

- **Status:** Accepted (treats a symptom, see Tradeoffs)
- **Date:** 2026-12
- **Scope:** `K` in `rag_chatbot/rag_common.py`, used by `/output`, `/ws`, `/jobs` and the eval harness. The CLI (`rag_chatbot.py`) still uses 3.

## Context

At k=3, TennisRulesBot's answers were only as good as its retrieval. On the 15-question dev set, retrieval hit 9/13 and answers scored 11/15 on two separate runs, and every failure traced back to retrieval: the answer chunk ranked 5th to 8th (Q4 5th, Q1 and Q8 6th, Q13 8th). Causes were vocabulary the PDF doesn't use ("tiebreak", "double fault") and answers buried in example cases. One failure (Q4) was a stable, confident wrong answer from an optional rule (No-Let). Raising k was the cheapest fix to try, but it costs tokens on every query, and I had chosen the setting on the same questions I was scoring.

## Decision

Retrieve 8 chunks (about 10% of the 86 chunks) on the API. Adopted under a rule written **before** the held-out generation runs: adopt k=8 if retrieval hit rate improves, answer accuracy is no worse than at k=3, and both out-of-scope refusals hold. `CACHE_VERSION` was bumped from `v1` to `v2`, because the cache fingerprint can't see a retrieval change.

## Evidence

| | Dev k=3 | Dev k=8 | Held-out k=3 | Held-out k=8 |
|---|---|---|---|---|
| Retrieval hit rate | 9/13 | 13/13 | 11/13 | 13/13 |
| End-to-end, keyword scoring | 11/15 (11/15 on rerun) | 15/15 (15/15 on rerun) | 13/15 | 15/15 |
| Out-of-scope refusals | 2/2 | 2/2 | 2/2 | 2/2 |
| Mean total tokens | 1,073 | 2,539 | 1,055 | 2,251 |
| Median latency | 2.07s | 2.36s | 1.84s | 1.80s |

- **Two independent sets agree.** The 15 held-out questions cover rules the dev set doesn't touch. Retrieval and answer improvements both reproduced, and the decision rule was met.
- **Every fixed failure was retrieval-driven.** At k=8 Q4 now picked the standard Rule 22 service let even with the No-Let chunk in context. Held-out Q9 ("Can I volley the serve back?") went from "context doesn't cover it" to the correct rule.
- **k=6 wasn't enough.** Retrieval-only runs on the first nine questions gave 6/9 at k=3, 7/9 at k=5 and 9/9 at k=6. Six questions written to be different in kind showed k=6 missed answer chunks ranked as deep as 8th, and k=8 was the smallest k with 13/13.
- **Cost is real but bounded.** Total tokens 2.4x on dev and 2.1x on held-out. Prompt tokens scale reliably with k (about 2.6x on both sets). Thinking tokens did not consistently rise (299 to 487 on dev, 281 to 266 on held-out), so that cost depends on the question more than on k.

## Tradeoffs accepted

- **Higher per-query cost.** About 2.1x to 2.4x the tokens, for roughly 0.3s more median latency on dev (the held-out latency difference is within noise).
- **It treats a symptom.** The k needed to hit every question was 8 on dev and 5 on held-out. A high number means retrieval itself is weak.
- **Wider framing risk.** Held-out Q5 (coaching) opened more permissively at k=8 ("Yes, your coach can give you advice…") than at k=3. The conditions are present in both, so it passed, but the headline is softer.
- **Optional rules can still be presented as the default.** Q1's k=3 answer dropped a "discretion of the sanctioning body" qualifier. k=8 fixed the retrieval, not the labelling problem.
- **Q8's echo of the system prompt is intermittent,** appearing once at k=3 and not on rerun. It is not fixed or reproduced.
- **CLI still at k=3.** k=8 was validated on the API's retrieval and prompt path, not the CLI's persistent chat session.

## Alternatives considered

| Alternative | Why not (now) |
|---|---|
| **Stay at k=3** | About 42% of the tokens, but 4 of 15 dev answers failed. |
| **k=6** | Looked like a full fix on 9 questions, then missed on the wider set. |
| **A larger k (10 or more)** | Not measured. k=8 already gave 13/13 on both sets, so there was no measured gap to close. |
| **Fix retrieval itself** (query rewriting, smaller chunks, hybrid keyword search, reranking) | The better long-term answer, since it would let a small k work. Not built or measured. |
| **Fine-tune the generator** | Wrong component, since the failures were retrieval-driven (ADR 0001). |

## What would change my mind

- **Retrieval fixed upstream.** If query rewriting, reranking or hybrid search made a small k reliable on a fresh question set, I'd drop k and the token cost.
- **Cost pressure.** If volume or quota made a 2.1x to 2.4x token cost significant, I'd trade accuracy for k, or look at a smaller model for generation.
- **A third question set disagreeing.** Both sets have now been inspected, so any further tuning needs fresh questions.

## Consequences

- Any change to chunking, k or the embedding model should be re-run against both question sets, with `--rescore` for any change to scoring.
- `CACHE_VERSION` has to be bumped by hand for retrieval changes.
- Not covered: single runs, 15 questions each, and the eval harness uses the sync path, so the API path itself hasn't been re-evaluated since the async changes (same chunks, model and prompt, so unaffected in principle).