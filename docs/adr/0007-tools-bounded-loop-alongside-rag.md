# ADR 0007: Tools the model chooses to call, in a bounded loop, alongside RAG

- **Status:** Accepted
- **Date:** 2026-12
- **Scope:** `tennis_tool_agent.py` (`MAX_TOOL_ROUNDS`, `tool_handlers`, the three tool functions)

## Context

RAG (ADR 0001) fits a large, mostly static document that most questions need. It doesn't fit three other kinds of question I wanted the tennis agent to handle:

- **Live data**: "Will rain delay the match in London?" can't be answered from a PDF.
- **Exact computation**: "Who's ahead at 5-4?" is a rule that should run as code, not be left to the model.
- **Mixed questions**: one message can need several of these at once ("Is the match in London going to be delayed, and who's ahead in the set at 5-4? Is Roger Federer the greatest of all time?").

So the model, not my code, has to decide whether anything external should run, and a question can need more than one round of calls.

## Decision

Give the model three tools through manual function calling and run them in a bounded loop.

- **Tools:** `match_delay_risk_from_weather` (geocode, then current weather from Open-Meteo, 5s timeouts), `resolve_set_score` (pure function of two integers, negatives return `Invalid`) and `get_document_lookup` (substring search over the 10 stored documents).
- **Manual, not automatic, function calling,** so the decision to call a tool can be inspected separately from its execution.
- **Bounded loop:** up to `MAX_TOOL_ROUNDS = 5`. Each round appends the model's turn, runs every requested call, and sends back one response part per call. The loop exits when the response has no function calls.
- **Failures are data, not exceptions.** Tools return structured errors (`location_not_found`, `weather_service_timeout`, `player_not_found`). Handler exceptions and unknown tool names come back as `tool_execution_failed` and `unknown_tool`, so the model can read them and recover.
- **A system instruction that restricts scope** ("only answer questions related to tennis"), not one that only describes it.

## Evidence

- **Tool selection works both ways.** Weather-only and scoring-only questions called the right tool. A tennis-history question called none and was answered directly. An invalid location made the model read the tool's error and ask a clarifying question instead of guessing.
- **One round trip is not enough.** The double-barreled London question showed the model's second response was itself another function call, which fixed one-hop code had nothing to run. I confirmed this by inspecting `function_calls`, so it was a gap in my loop, not a model reasoning failure.
- **Parallel calls exposed a bug of mine.** The code kept only the last tool's result when several tools were called in the same turn, but the model needs a response for every call. Moving the append inside the per-call loop fixed it.
- **The three-tool question behaved as intended.** Weather and scoring fired in parallel on round one, the loop exited by `break` once no calls remained, and the model did **not** call `get_document_lookup` for the Federer part. He isn't in the stored documents, so it answered from its own knowledge.
- **The system prompt failed in two opposite ways before it was fixed.** With none, the model took the tool description as its whole scope and refused an ordinary tennis question. With a description of its knowledge, it answered an unrelated question about popular cities. Only an instruction that explicitly restricts and redirects fixed both.
- **Hardening from review:** a `for ... else` reported "hit max iterations" even when the final text arrived on round 5 (now decided after the loop), and negative game counts were treated as "In Progress" (now `Invalid`).

## Tradeoffs accepted

- **Each hop is another model call.** Against the free tier's 5 requests per minute, a three-round question costs three of them. `range(5)` caps rounds per question, not calls per minute.
- **Quality depends on the model's decisions.** A wrong tool, bad arguments or needless extra rounds are all possible, and the loop doesn't log why it kept calling.
- **The scope restriction is a soft guardrail.** It holds only while the model complies. `tennis_analyst_bot.py`'s `is_tennis_related` field is stronger, since code checks a boolean.
- **The agent answers from the model's own knowledge when no tool applies.** That's deliberate here, but it's the opposite of the rules bot, which must refuse anything outside its document.
- **Brittle tools.** `get_document_lookup` is a plain substring match, so "Federer" works but "Fed" would not. `resolve_set_score` returns a bare status with no player identifier.
- **No output validation.** `validate_output` (ADR 0004) isn't applied to this agent.

## Alternatives considered

| Alternative | Why not |
|---|---|
| **RAG only** | Always retrieves, so it can't fetch live weather, run an exact rule, or skip retrieval when it isn't needed. Right for the rules PDF (ADR 0001), wrong for these questions. |
| **A single round trip** | Tried first. It broke on the first question needing two sequential calls. |
| **An unbounded loop** | A confused model could call tools forever, against a 5 requests per minute limit. |
| **A higher cap than 5** | The longest chain I tested needed two rounds. I saw no case that needed more. Not measured beyond that. |
| **Automatic function calling in the SDK** | Hides the decision I wanted to inspect. Not tried. |
| **Code-side routing** (classify the question, then call the right function) | Deterministic and cheap, but needs a rule or classifier per question type, and mixed questions need rules for combinations. Not built. |
| **Let the model do the scoring itself** | Set-score logic is a fixed rule, so code gives the same answer every time. |

## What would change my mind

- **A tighter quota.** If extra round trips cost too much, move routing into code, or serve the common cases with a single retrieval call.
- **Unreliable tool choices on a larger test.** Then I'd route in code and keep the model for wording.
- **A larger document set where only some questions need retrieval.** Exposing retrieval as a tool would stop paying for embedding on every message. `get_document_lookup` is a small version of this.
- **The rules bot needing live data** (for example rain-delay rules plus current weather). Then the weather tool would be added to it, with the guardrail from ADR 0004 applied to its output.

## Consequences

- The two systems are separate. The rules bot is RAG only, the agent is tools only, and nothing combines them yet.
- Not measured: how often the model makes unnecessary calls, latency per round, or behaviour across many runs. All the evidence above is single manual runs on a handful of questions, not an eval set.
- Worth adding: log the round count per question to catch a model that is inefficient rather than stuck, and an output check like `validate_output` on the final text.