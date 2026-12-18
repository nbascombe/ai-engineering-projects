"""
Reset state between simulation runs. Run from the repo root with workers idle.

Clears: answer/stale cache (rag:*), real limiter (ratelimit:*), fake counters
(fake:*), the RQ queue and its failed/finished/scheduled registries, and
archives logs/llm_calls.jsonl so the next run's log holds only that run.
Uses REDIS_URL (default database 0), so test runs should point it at database 1.

    python reset_sim.py [--keep-log]
"""
import argparse
import os
import time

import redis
from rq import Queue

from rag_chatbot.rag_common import REDIS_URL

parser = argparse.ArgumentParser()
parser.add_argument("--keep-log", action="store_true")
args = parser.parse_args()

text = redis.Redis.from_url(REDIS_URL, decode_responses=True)
c = text.connection_pool.connection_kwargs
print(f"redis {c.get('host')}:{c.get('port')} db {c.get('db', 0)}")
for pattern in ("rag:*", "ratelimit:*", "fake:*"):
    keys = list(text.scan_iter(pattern))
    if keys:
        text.delete(*keys)
    print(f"deleted {len(keys):>4} keys  {pattern}")

queue = Queue("llm", connection=redis.Redis.from_url(REDIS_URL))   # RQ needs the non-decoding connection
print(f"queue depth before: {len(queue)}")
queue.empty()
for name in ("failed_job_registry", "finished_job_registry", "scheduled_job_registry"):
    try:
        registry = getattr(queue, name)
        ids = list(registry.get_job_ids())
        for job_id in ids:
            registry.remove(job_id, delete_job=True)
        print(f"cleared {len(ids):>4} jobs  {name}")
    except Exception as e:
        print(f"could not clear {name}: {type(e).__name__}: {e}")
try:
    running = len(queue.started_job_registry.get_job_ids())
    if running:
        print(f"WARNING: {running} job(s) still running. Stop the workers and rerun this.")
except Exception:
    pass
print(f"queue depth after:  {len(queue)}")

log = os.path.join("rag_chatbot", "logs", "llm_calls.jsonl")
if not args.keep_log and os.path.exists(log):
    archived = log.replace(".jsonl", f"_{int(time.time())}.jsonl")
    os.rename(log, archived)
    print(f"archived log -> {archived}")
print("If anything above failed, stop the workers and run: redis-cli -n <db> FLUSHDB (then restart them).")