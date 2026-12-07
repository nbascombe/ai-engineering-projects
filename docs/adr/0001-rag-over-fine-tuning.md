# ADR 0001: Use RAG, not fine-tuning, for TennisRulesBot

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `rag_chatbot/` (CLI, `/output`, `/ws`, `/jobs`)

## Context

TennisRulesBot answers questions about the 2026 ITF Rules of Tennis PDF (86 chunks after skipping the first 6 pages) and must refuse anything the document doesn't cover. Requirements that shaped the decision:

- Answers must be grounded in the document, with out-of-scope questions refused rather than answered from the model's own knowledge.
- The source changes: the ITF publishes a new edition each year.
- It runs on a free tier (5 requests/minute, about 20/day on the primary model), so per-query cost and call count matter.
- I wanted to trace any wrong answer to a cause. Retrieval and generation had to be separately diagnosable.

## Decision

Keep the knowledge in the document and retrieve it at query time (RAG: chunk, embed, store in ChromaDB, retrieve top-k, answer only from that context). Do not fine-tune.

## Evidence

- **The failures I measured were retrieval failures, which fine-tuning the generator would not fix.** At k=3, retrieval hit 9/13 and answers scored 11/15 on two runs. Every failure traced back to the answer chunk ranking 5th to 8th, caused by vocabulary the PDF doesn't use ("tiebreak" vs "tie-break game", "double fault" vs "serves two consecutive faults") and by answers buried in example cases. When the right chunk was retrieved, the answer was right (9/9).
- **Fixing retrieval worked.** Raising k to 8 gave retrieval 13/13 and answers 15/15 on the dev set, confirmed on a separate held-out set (retrieval 11/13 to 13/13, answers 13/15 to 15/15), with both out-of-scope refusals intact. (README section 6.)
- **Grounding and refusal came from the retrieved context plus the system instruction,** not from model training. The bot says "not in the context" for football and topspin questions, and didn't name the Wimbledon winner when the PDF didn't contain it.
- **The knowledge changes yearly.** Updating RAG means re-embedding the changed chunks and bumping `CACHE_VERSION`. Fine-tuning would mean building training data and retraining.
- **Failures are inspectable.** I could read the retrieved chunks for any wrong answer (the Q4 No-Let answer came from an optional-rule chunk in context). A fine-tuned model gives no equivalent trace.

## Tradeoffs accepted

- **Per-query cost.** k=8 costs about 2.4x the total tokens of k=3 (2,539 vs 1,073 on the dev set, 2.1x on held-out), for about 0.3s more median latency. Every query pays for retrieval and a longer prompt.
- **Retrieval is the bottleneck.** The bot is only as good as its retrieval, and k=8 treats a weakness rather than removing it (the k needed to hit every question was 8 on dev and 5 on held-out).
- **Optional rules can be presented as the default.** The model answered from the optional No-Let rule at k=3 (Q4). Context grounding doesn't prevent this.
- **Prompt-injection exposure.** Behaviour is controlled by a system prompt, which a user can try to extract. This is a behaviour problem, handled by a validator ([ADR 0004](0004-validate-completed-output.md)), not by fine-tuning.

## Alternatives considered

| Alternative | Why not (now) |
|---|---|
| **Fine-tune on the rules** | Poor fit for precise, changing facts, gives no source trace, and doesn't address the retrieval-driven failures. Needs a labelled Q&A set I don't have. I did not try it, so this is reasoning, not a measured comparison. |
| **Put the whole PDF in the prompt** | The PDF is roughly 100k characters (86 chunks of up to 1,200), about 25k tokens by my rough estimate. That is about 10x the k=8 prompt on every call, against a 5 requests/minute limit, and irrelevant text can hurt answer quality ("lost in the middle"). Not measured. |
| **Hybrid: fine-tune for refusal behaviour and answer style, RAG for facts** | Plausible, but prompting already handles refusal (2/2 on both sets) and format, so there is no measured gap for tuning to close. |
| **Stay at k=3** | Cheaper (about 40% of the tokens), but 4 of 15 dev answers failed. |

## What would change my mind

- **Stable source and very high volume.** If the rules stopped changing and traffic made the 2.4x token cost significant, fine-tuning (or a smaller model trained on a Q&A set) could cut cost per query.
- **A behaviour gap prompting can't close.** For example, consistent house style, strict output schemas or refusals that the system prompt can't reliably enforce. Then tune for behaviour and keep RAG for facts.
- **Retrieval fixed upstream.** If query rewriting, reranking or hybrid search made a small k reliable, the cost argument for RAG gets stronger. If retrieval stayed weak at any k, I'd look at tuning the embedding model, not the generator.
- **Needing to cite exactly.** This argues for RAG even more strongly, so it wouldn't change the decision.

## Consequences

- The system stays dependent on retrieval quality, so the eval harness (section 6) is the main safety net. Any change to chunking, k or the embedding model should be re-run against both question sets, and a third fresh set before further tuning.
- Knowledge updates are cheap, but `CACHE_VERSION` must be bumped by hand when the PDF or retrieval settings change.