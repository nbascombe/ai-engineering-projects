# Architecture Decision Records

Decisions on TennisRulesBot (`rag_chatbot/`) and the tennis tool agent (`tennis_tool_agent.py`), each written with the evidence I measured, the tradeoffs I accepted, the alternatives I considered and what would change my mind. Format: context, decision, evidence, tradeoffs, alternatives, what would change my mind, consequences.

| # | Decision | Status | Evidence in one line |
|---|---|---|---|
| [0001](0001-rag-over-fine-tuning.md) | RAG, not fine-tuning | Accepted | Failures were retrieval failures (answer chunk ranked 5th to 8th), which tuning the generator wouldn't fix |
| [0002](0002-retrieve-k8-not-k3.md) | Retrieve 8 chunks, not 3 | Accepted (treats a symptom) | Retrieval 9/13 to 13/13 on dev and 11/13 to 13/13 on held-out, at 2.1x to 2.4x tokens |
| [0003](0003-fallback-chain-before-first-token.md) | Tiered fallback, only before the first token | Accepted | Each tier forced and checked in the log; real 503 and 429s handled |
| [0004](0004-validate-completed-output.md) | Validate the completed answer, not a buffered stream | Accepted | Baseline 4/7 prompts leaked; offline check 16 flagged, 106 passed over 122 cases |
| [0005](0005-queue-shared-limiter-depth-cap.md) | Queue with a shared limiter and a depth cap | Accepted | 100-user burst: no queue gave 90% degraded answers behind a 0% HTTP error rate |
| [0006](0006-ws-history-questions-not-context.md) | `/ws` history stores questions, not retrieved context | Accepted | Prompt tokens over three turns 12,987 to 6,755 (-48%) |
| [0007](0007-tools-bounded-loop-alongside-rag.md) | Model-chosen tools in a bounded loop, alongside RAG | Accepted | A one-hop loop broke on a two-tool question; the three-tool question called tools in parallel and correctly skipped one |
| [0008](0008-host-on-cloud-run-with-upstash.md) | Host on Cloud Run with Upstash Redis, with a reduced public surface | Accepted | All live checks used 3 Gemini calls; spoofed `X-Forwarded-For` didn't bypass the rate limit; cold start 14.8s |
| [0009](0009-keyless-no-traffic-deploys.md) | Keyless deploys that smoke-test a no-traffic candidate first | Accepted | Merge to live in 220s; the failure drill left traffic on the previous revision; no key stored in GitHub |

## How the decisions connect

- **0001 and 0002** decide what the system is and how well it retrieves.
- **0003 and 0004** decide how it fails safely: model outages, quota errors and hijacked output.
- **0005 and 0006** decide how it scales: bursts of users and growing conversations.
- **0007** decides how the system reaches beyond its documents: live data and exact computation through tools the model chooses to call.
- **0008 and 0009** decide how it runs in public. 0008 covers hosting at £0 and which earlier decisions are switched on live (0003, 0004 and the limits are; the 0005 queue isn't). 0009 covers how a change reaches users: keyless sign-in, single-purpose accounts, and a smoke test before any traffic moves.

## Limits that apply to all of them

- The two question sets (15 questions each) have been inspected, so neither can validate further tuning. A third, fresh set is needed first.
- Most results are single runs on one machine. Load tests used a fake Gemini that enforces the real rate limit, but its latencies are my assumptions.
- Where a decision rests on reasoning rather than a measured comparison (for example not trying fine-tuning), the ADR says so.

## If I rebuilt it from scratch

The system I'd rebuild is the queued path (ADR 0005), because it is where my own prediction was wrong. I measured 10 workers against a fake API that enforces 5 requests per minute per model, and I expected no throughput gain and some rejections. What I got was all 100 users answered, but 39 of them on the backup model, because I had modelled the primary's limiter as the whole system and forgotten that the backup has its own. The root cause was that waiting jobs race on a shared counter, with no ordering, and give up after 90 seconds. So I would change four things. First, make waiting fair with a ticket queue, so the oldest job gets the next slot. Second, make the overflow to the backup model a deliberate decision with its own notice, not a side effect of a timeout that says the primary is "unavailable". Third, set the depth cap from the formula (rate times tolerable wait, minus one) instead of 50. At 5 per minute and a 2-minute target that gives about 9, and my cap-10 run finished in 121.5s against 13.5 minutes at depth 50. Fourth, stop tying up a worker while it waits for a limiter slot. Before any of that I'd validate the fake against 10 to 15 real calls, because every number in that ADR rests on my assumed latency. The deeper lesson, which I would apply to the other ADRs too, is to model every limit in the system before predicting how it behaves, and to measure outcomes by tier instead of by HTTP status, since a degraded answer is still a 200.

*Update (December 2026): the default is now 10, sized with this formula (run D).*
