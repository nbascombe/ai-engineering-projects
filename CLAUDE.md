# Claude Code – Project Rules

These rules apply to every session in this project. When in doubt, stop and ask me.

## Boundaries
- Work only inside this project folder. Never read or change files elsewhere on my Mac.
- Never read `.env` files, keys, tokens or credentials unless I name a specific file.
- Never put secrets into code, logs, docs or external services.

## Git and GitHub
- You may run `git status`, `git diff`, `git log` and `git branch` freely.
- Never commit, push, pull, merge, rebase, reset or create branches without my explicit OK.
- Don't add Co-Authored-By or other AI attribution lines to commits.
- Never discard or overwrite my uncommitted work.

## Destructive or risky actions
- Ask before deleting files, overwriting config/env/database files, or running anything irreversible. Say exactly what will be affected.
- Ask before installing or upgrading packages or adding dependencies.
- Ask before calling external or paid APIs (e.g. Anthropic, OpenAI), deploying, or anything that could cost money.

## Coding
- Read the existing structure before changing things, and follow its conventions.
- Keep changes focused. Don't touch unrelated files.
- Explain significant structural changes before making them.
- Run tests when I ask, or when they're clearly safe and local.

## When you finish a task, summarise
- Files created and modified, and what changed
- Tests run and their results
- Anything that still needs my attention

---

# Project context

## What this repo is
A learning portfolio building towards AI engineering roles. The main project is
`rag_chatbot/`: a RAG chatbot over the ITF Rules of Tennis PDF
(`rag_chatbot/documents/2026-rules-of-tennis-english.pdf`), served by FastAPI,
with Gemini as the LLM, Chroma for retrieval, Redis for cache/limits/queue and
RQ for background jobs. `rag_chatbot/README.md` is the detailed write-up
(numbered sections, problem/approach/outcome style). Design decisions live in
`docs/adr/` (ADRs 0001–0009). Read these before changing behaviour they cover.

## Key files
- `rag_chatbot/rag_common.py` – shared config: `MODEL`, `FALLBACK_CHAIN`, `REDIS_URL`, call logging (`LOG_TO_FILE`, `LOG_TO_STDOUT`), `open_index_client()`. Loads `.env`.
- `rag_chatbot/rag_api.py` – the API: `/health`, `/output` (streaming), `/ws` (WebSocket chat), `/jobs` (RQ queue), limits, origin check, startup `[config]` print. Also holds `CACHE_VERSION` and the cache key helper `make_cache_key()`.
- `rag_chatbot/worker_tasks.py` – RQ worker tasks, shared Gemini limiter (`GEMINI_RPM`).
- `rag_chatbot/fake_llm.py` – fake Gemini client for load/limit testing (`FAKE_LLM=1`). Uses Redis for its own rate-limit window (`fake:*` keys).
- `rag_chatbot/build_index.py` – builds the Chroma index ahead of time into `rag_chatbot/chroma_db/` (committed, 86 chunks).
- `rag_chatbot/fallback.py`, `eval_rag.py`, `check_validator.py`, `check_fake_llm.py` – fallback chain, evals, offline checks.
- Root `load_test.py`, `reset_sim.py`, `check_rate_limiter.py` – load simulation helpers.

## How to run locally (macOS)
```
uvicorn rag_chatbot.rag_api:app
rq worker llm --with-scheduler --worker-class rq.SimpleWorker   # SimpleWorker avoids the macOS fork crash
python -m rag_chatbot.build_index                              # prints "Index already exists" if present
```
Put all environment variables on the same line as the command. `FORCE_FAIL` and
`GEMINI_RPM` go on the worker command, not on uvicorn. The full list of variables
and defaults is the configuration table in `rag_chatbot/README.md`.

## Conventions learned the hard way
- **Redis clients must come from `REDIS_URL`.** Always `redis.Redis.from_url(REDIS_URL, ...)` (sync or `redis.asyncio`). Never a zero-argument `Redis()`: two stale ones silently overrode the config in Part 1. Check with:
  `grep -rn "Redis(" --include="*.py" rag_chatbot/ | grep -v from_url` (should print nothing).
- **Test on Redis database 1 with the fake LLM**, so the real cache in database 0 is untouched:
  `REDIS_URL=redis://localhost:6379/1 FAKE_LLM=1 ...`. Use `redis-cli -n 1 FLUSHDB` between tests; never flush database 0 without asking.
- **Load tests need the limits off:** `RATE_LIMIT_PER_MIN=0 DAILY_LLM_CAP=0`, otherwise the burst is throttled.
- **Real Gemini calls cost free-tier quota** (about 20/day). Building the index from scratch is about 86 embedding calls. Use `FAKE_LLM=1` unless I say otherwise.
- **Never print secrets.** The startup `[config]` line prints host/port/db from the client's connection kwargs, never the full Redis URL.
- If the PDF or chunking changes, rebuild the index and bump `CACHE_VERSION`.
- The queue-depth cap uses an in-process `asyncio.Lock`, so run uvicorn as a **single process** (no multiple workers, no `--reload` in containers).
- Keep the project's `print(...)` convention for now; don't migrate to `logging` unless asked.
- Docs: when behaviour changes, update `rag_chatbot/README.md` (sections, config table) and, if it's a capability, the root README's project table (and the project's entry below it).

@CLAUDE.local.md