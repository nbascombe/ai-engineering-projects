"""
Offline check of fake_llm.py. Needs Redis running, no API calls.

Fast run (latency 0.3s, no tail):
    FAKE_LATENCY_S=0.3 FAKE_TAIL_PROB=0 python check_fake_llm.py
Real-timing run (one ~3s call):
    FAKE_TAIL_PROB=0 python check_fake_llm.py

Run from the repo root.
"""
import asyncio
import os
import time

from rag_chatbot import fake_llm
from rag_chatbot.fake_llm import FakeClient, LATENCY_S, RPM_LIMIT, WINDOW_S, _sync_redis
from rag_chatbot.fallback import InjectedFault, is_fallback_worthy
from rag_chatbot.rag_common import validate_output

failures = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name} {detail}")
    if not ok:
        failures.append(name)


# Avoid straddling a clock-aligned window boundary mid-test.
if time.time() % WINDOW_S > WINDOW_S - 15:
    wait = WINDOW_S - time.time() % WINDOW_S + 1
    print(f"near a window boundary, waiting {wait:.0f}s")
    time.sleep(wait)

client = FakeClient()
model = f"check-{int(time.time())}"
r = _sync_redis()

# 1. latency
t0 = time.perf_counter()
resp = client.models.generate_content(model=model, contents="x")
took = time.perf_counter() - t0
check("one call takes about FAKE_LATENCY_S", 0.75 * LATENCY_S <= took <= 1.3 * LATENCY_S,
      f"({took:.2f}s vs {LATENCY_S}s)")
check("answer passes validate_output", validate_output(resp.text)[0])

# 2. rate limit: calls 2..RPM ok, the next raises a fallback-worthy 429
for _ in range(RPM_LIMIT - 1):
    client.models.generate_content(model=model, contents="x")
try:
    client.models.generate_content(model=model, contents="x")
    check(f"call {RPM_LIMIT + 1} raises 429", False, "(no exception)")
except InjectedFault as e:
    check(f"call {RPM_LIMIT + 1} raises 429", e.code == 429)
    check("429 is fallback-worthy", is_fallback_worthy(e))
check("429 counter == 1", r.get(f"fake:429:{model}") == "1", f"(got {r.get(f'fake:429:{model}')})")
check("attempt counter == RPM+1", r.get(f"fake:calls:{model}") == str(RPM_LIMIT + 1))


# 3. async stream
async def stream_check():
    m2 = model + "-async"
    stream = await client.aio.models.generate_content_stream(model=m2, contents="x")
    it = stream.__aiter__()
    first = None
    async for chunk in it:                    # same pattern as fallback._first_text_chunk
        if chunk.text:
            first = chunk
            break
    text = first.text if first else ""
    async for chunk in it:
        text += chunk.text or ""
    check("stream yields text, passes validate_output", bool(text) and validate_output(text)[0])
    try:
        for _ in range(RPM_LIMIT):
            await client.aio.models.generate_content_stream(model=m2, contents="x")
        check("async 429 after the limit", False, "(no exception)")
    except InjectedFault as e:
        check("async 429 after the limit", e.code == 429)

asyncio.run(stream_check())

# 4. embedding length must match the stored collection
emb = client.models.embed_content(model="m", contents="hello").embeddings[0].values
try:
    import chromadb
    base = os.path.join(os.path.dirname(os.path.abspath(fake_llm.__file__)), "chroma_db")
    col = chromadb.PersistentClient(path=base).get_collection("tennis_rules")
    dim = len(col.get(limit=1, include=["embeddings"])["embeddings"][0])
    check("embedding length matches collection", len(emb) == dim, f"(fake {len(emb)}, collection {dim})")
except Exception as e:
    print(f"SKIP  collection dimension check ({type(e).__name__}: {e})")

print("\nAll checks passed." if not failures else f"\nFAILED: {failures}")
raise SystemExit(1 if failures else 0)