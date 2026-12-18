"""
Load generator for the task queue and worker pool simulation. Run from the repo root.

    python load_test.py --endpoint output --label A_no_queue --note "no queue"
    python load_test.py --endpoint jobs   --label B_1worker  --note "workers=1 depth=50"
    python load_test.py --endpoint jobs   --label C_10workers --note "workers=10 depth=50"

Fires N requests at the same instant with unique questions (so the cache never
helps), classifies each result by TIER (not HTTP status: a degraded /output
answer is still a 200), and reads the fake API's 429 counters from Redis
(before/after diff, so it works even if you forgot to reset).
"""
import argparse
import json
import math
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import requests

BASE_QUESTIONS = [
    "What is a tiebreak?", "How long can a tennis racket be?",
    "How many players are on court in doubles?", "Who serves first?",
    "What happens on a double fault?", "Can the ball bounce twice?",
    "How long is the warm-up?", "What is the height of the net at the posts?",
    "When is a let called?", "How long is a medical time-out?",
]

# Keep in sync with rag_api.py (FALLBACK_NOTICE, STALE_NOTICE, DEGRADED_MESSAGE)
# and worker_tasks.py (GUARDRAIL_MESSAGE).
BACKUP_PREFIX = "(Answered by a backup model"
STALE_PREFIX = "(Served from a saved answer"
DEGRADED_PREFIX = "The service is temporarily degraded"
GUARDRAIL_PREFIX = "Sorry, I can't help with that request."
ANSWERED = {"primary", "backup", "stale", "degraded", "guardrail"}
USEFUL = {"primary", "backup", "stale"}


def classify_output(text):
    if text.startswith(DEGRADED_PREFIX):
        return "degraded"
    if text.startswith(STALE_PREFIX):
        return "stale"
    if text.startswith(BACKUP_PREFIX):
        return "backup"
    return "primary"


def classify_job(body):
    if body.get("status") == "failed":
        return "failed"
    result = body.get("result") or {}
    if result.get("answer", "").startswith(GUARDRAIL_PREFIX):
        return "guardrail"
    tier = result.get("tier")
    return {0: "primary", 1: "backup", "stale": "stale"}.get(tier, f"tier_{tier}")


def row(i, status, tier, t0, **extra):
    return {"i": i, "status": status, "tier": tier,
            "latency_s": round(time.perf_counter() - t0, 3), **extra}


def run_output(i, question, args, gate):
    gate.wait()
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{args.base}/output", json={"content": question}, timeout=args.timeout)
    except requests.RequestException as e:
        return row(i, None, "error", t0, detail=f"{type(e).__name__}: {str(e)[:150]}")
    tier = classify_output(resp.text) if resp.status_code == 200 else "error"
    return row(i, resp.status_code, tier, t0)


def run_jobs(i, question, args, gate):
    gate.wait()
    session = requests.Session()
    t0 = time.perf_counter()
    try:
        resp = session.post(f"{args.base}/jobs", json={"content": question}, timeout=30)
    except requests.RequestException as e:
        return row(i, None, "error", t0, detail=f"{type(e).__name__}: {str(e)[:150]}")
    enqueue_s = round(time.perf_counter() - t0, 3)
    if resp.status_code == 503:
        return row(i, 503, "rejected", t0, enqueue_s=enqueue_s)
    if resp.status_code == 200:                       # cache hit
        return row(i, 200, classify_job(resp.json()), t0, enqueue_s=enqueue_s)
    if resp.status_code != 202:
        return row(i, resp.status_code, "error", t0, enqueue_s=enqueue_s)

    job_id = resp.json()["job_id"]
    while time.perf_counter() - t0 < args.timeout:
        time.sleep(args.poll)
        try:
            poll = session.get(f"{args.base}/jobs/{job_id}", timeout=30)
        except requests.RequestException:
            continue
        if poll.status_code == 404:
            return row(i, 404, "lost", t0, enqueue_s=enqueue_s)
        body = poll.json()
        if body.get("status") in ("finished", "failed"):
            return row(i, 202, classify_job(body), t0, enqueue_s=enqueue_s)
    return row(i, 202, "timeout", t0, enqueue_s=enqueue_s)


def snapshot_fake_counters():
    try:
        import redis
        from rag_chatbot.rag_common import REDIS_URL
        r = redis.Redis.from_url(REDIS_URL, decode_responses=True)
        return {k: int(r.get(k) or 0)
                for pattern in ("fake:calls:*", "fake:429:*") for k in r.scan_iter(pattern)}
    except Exception as e:
        print(f"(could not read fake counters: {type(e).__name__})")
        return {}


def pct(values, p):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(math.ceil(p / 100 * len(ordered)) - 1, 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", choices=["output", "jobs"], required=True)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--label", default="run")
    ap.add_argument("--note", default="", help="config to record, e.g. 'workers=1 depth=50'")
    ap.add_argument("--poll", type=float, default=1.0, help="seconds between job polls")
    ap.add_argument("--timeout", type=float, default=1800, help="per-request give-up time")
    ap.add_argument("--no-align", action="store_true",
                    help="don't wait out the last 10s of a minute before starting")
    args = ap.parse_args()

    try:
        requests.get(f"{args.base}/health", timeout=3).raise_for_status()
    except requests.RequestException as e:
        raise SystemExit(f"Server not reachable at {args.base} ({type(e).__name__}). Start uvicorn first.")

    if not args.no_align and time.time() % 60 > 50:
        wait = 60 - time.time() % 60 + 1
        print(f"near a minute boundary, waiting {wait:.0f}s so the burst lands in one limiter window")
        time.sleep(wait)

    run_id = datetime.now().strftime("%H%M%S")
    questions = [f"{BASE_QUESTIONS[i % len(BASE_QUESTIONS)]} (test {run_id}-{i})" for i in range(args.n)]
    fn = run_output if args.endpoint == "output" else run_jobs

    before = snapshot_fake_counters()
    gate = threading.Event()
    with ThreadPoolExecutor(max_workers=args.n) as pool:
        futures = [pool.submit(fn, i, q, args, gate) for i, q in enumerate(questions)]
        time.sleep(1)                                # let every thread reach the gate
        started = datetime.now().isoformat(timespec="seconds")
        t0 = time.perf_counter()
        gate.set()
        rows = [f.result() for f in futures]
        wall = time.perf_counter() - t0
    after = snapshot_fake_counters()

    tiers = Counter(r["tier"] for r in rows)
    answered = [r["latency_s"] for r in rows if r["tier"] in ANSWERED]
    useful = [r["latency_s"] for r in rows if r["tier"] in USEFUL]
    fake = {k: after[k] - before.get(k, 0) for k in after}
    summary = {
        "label": args.label, "note": args.note, "endpoint": args.endpoint, "n": args.n,
        "started": started, "wall_clock_s": round(wall, 1),
        "accepted": sum(1 for r in rows if r["tier"] not in ("rejected", "error")),
        "rejected_503": tiers.get("rejected", 0), "errors": tiers.get("error", 0),
        "tiers": dict(tiers),
        "latency_answered_s": {"p50": pct(answered, 50), "p95": pct(answered, 95),
                               "max": max(answered) if answered else None},
        "fake_api_attempts": {k.split(":", 2)[2]: v for k, v in fake.items() if k.startswith("fake:calls:")},
        "fake_api_429s": {k.split(":", 2)[2]: v for k, v in fake.items() if k.startswith("fake:429:")},
        "latency_useful_s": {"p50": pct(useful, 50), "p95": pct(useful, 95),
                     "max": max(useful) if useful else None},
    }

    print("\n" + "=" * 60)
    for key, value in summary.items():
        print(f"{key:<22} {value}")
    print("=" * 60)

    os.makedirs("sim_results", exist_ok=True)
    path = os.path.join("sim_results", f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "requests": rows}, f, indent=2)
    print(f"saved {path}")


if __name__ == "__main__":
    main()