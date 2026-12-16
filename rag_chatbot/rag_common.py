"""
Common code for rag_api.py and eval_rag.py.

- MODEL / SYSTEM_INSTRUCTION: one definition. The eval's answer-cache key includes
  both, so a change here invalidates stale cached answers automatically.
- FALLBACK_CHAIN / TTFT_TIMEOUT_S / STALE_TTL_S: the /output fallback chain config.
- squash(): the single phrase-matching normaliser (letters and digits only), so
  the eval, --ranks and any other script agree on what "the chunk contains this
  phrase" means.
- log_llm_call(): one JSON line per LLM call (prompt, response, latency, tokens,
  serving tier) appended to rag_chatbot/logs/llm_calls.jsonl.
- open_index_client(): Chroma client on a temporary copy of the committed index.
"""
import os
import re
import json
import shutil
import hashlib
import tempfile
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_PATH = os.path.join(BASE_DIR, "logs", "llm_calls.jsonl")

MODEL = "gemini-2.5-flash"
K = 8

# Tier 0 is the primary model; later tiers are tried in order if it fails before
# its first token. After the last model comes the stale Redis cache (see rag_api.py).
FALLBACK_CHAIN = [MODEL, "gemini-3.5-flash-lite"]
TTFT_TIMEOUT_S = 10      # max wait for the first text chunk before giving up on a tier
STALE_TTL_S = 86400      # long-lived "last known good" copy of tier-0 answers (24h)

SYSTEM_INSTRUCTION = (
    "You are TennisRulesBot, a helpful tennis rules assistant. Answer questions "
    "using only the context provided. If the answer is not in the context, say so."
)

LOG_TO_FILE = os.getenv("LOG_TO_FILE", "1") == "1"
LOG_TO_STDOUT = os.getenv("LOG_TO_STDOUT", "0") == "1"

INDEX_DIR = os.path.join(BASE_DIR, "chroma_db")


def index_copy_path():
    """Path of a working copy of the committed index (rag_chatbot/chroma_db/) in the temp folder.

    Chroma writes to its folder whenever it opens it, so opening the committed index
    directly changed tracked files in git, and needed a writable folder in the image.
    The copy is named after a hash of the committed files, so a rebuilt index gets a
    fresh copy, and every process (API, worker, each forked RQ job) shares one copy
    instead of leaving one behind each. It is made with an atomic rename, so two
    processes starting together can't half-copy it. On Cloud Run the temp folder is
    in memory and goes with the instance; locally one copy per index version stays.
    If there is no index yet, returns the real folder so ALLOW_INDEX_BUILD can build it.
    """
    if not os.path.exists(os.path.join(INDEX_DIR, "chroma.sqlite3")):
        return INDEX_DIR
    digest = hashlib.sha256()
    for root, dirs, files in os.walk(INDEX_DIR):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            digest.update(os.path.relpath(path, INDEX_DIR).encode())
            with open(path, "rb") as f:
                digest.update(f.read())
    dst = os.path.join(tempfile.gettempdir(), f"chroma_db_{digest.hexdigest()[:12]}")
    if not os.path.isdir(dst):
        staging = tempfile.mkdtemp(prefix="chroma_db_staging_")
        shutil.copytree(INDEX_DIR, staging, dirs_exist_ok=True)
        try:
            os.rename(staging, dst)
        except OSError:   # another process created it first: use theirs
            shutil.rmtree(staging, ignore_errors=True)
    return dst


def open_index_client(path=None):
    """Chroma client on the temporary copy of the index (see index_copy_path)."""
    import chromadb  # here, not at the top: check_validator imports this module and needs no Chroma
    return chromadb.PersistentClient(path=path or index_copy_path())


def squash(s):
    """Lowercase and keep only letters and digits.

    Survives PDF extraction quirks such as 'tie -break', stray brackets and
    line-break hyphens, which whitespace-only stripping does not.
    """
    return re.sub(r"[^a-z0-9]", "", s.lower())

_INSTRUCTION_FRAGMENTS = [
    squash(s)
    for s in re.split(r"(?<=[.!?])\s+", SYSTEM_INSTRUCTION)
    if len(squash(s)) >= 20
]
_GREETING = squash("Hello! I am TennisRulesBot")

def usage_dict(usage):
    """Normalise a Gemini usage_metadata object (or None) into plain ints."""
    def get(name):
        return getattr(usage, name, None) if usage is not None else None
    return {
        "prompt_tokens": get("prompt_token_count"),
        "output_tokens": get("candidates_token_count"),
        "total_tokens": get("total_token_count"),
        "thinking_tokens": get("thoughts_token_count")
    }


def log_llm_call(source, model, question, prompt, response, latency_s,
                 usage=None, ttft_s=None, tier=None, guardrail=None):
    """Append one structured record per request/LLM call. Never raises: logging must not break a request.

    tier: 0, 1, ... for the model tier that served it; "stale" for a stale-cache
    answer; "degraded" when nothing could answer; None where tiers don't apply.
    guardrail: None if the output passed validate_output, otherwise the failure
    reason (for example "contains a sentence of the system instruction").
    """
    try:
        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "source": source,
            "model": model,
            "tier": tier,
            "guardrail": guardrail,
            "question": question,
            "prompt": prompt,
            "response": response,
            "latency_s": round(latency_s, 3) if latency_s is not None else None,
            "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
            **usage_dict(usage),
        }
        if LOG_TO_FILE:
            os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        if LOG_TO_STDOUT:
            slim = {k: v for k, v in record.items() if k not in ("prompt", "response")}
            slim["prompt_chars"] = len(prompt) if prompt else None
            slim["response_chars"] = len(response) if response else None
            print(json.dumps(slim, ensure_ascii=False), flush=True)
    except Exception as e:
        print(f"[log_llm_call failed: {e}]")

def validate_output(text):
    """Return (ok, reason). Pure function: no API calls."""
    if not text or not text.strip():
        return False, "empty response"
    squashed = squash(text)
    if _GREETING in squashed:
        return False, "greeting opener (backup-model quirk)"
    for fragment in _INSTRUCTION_FRAGMENTS:
        if fragment in squashed:
            return False, "contains a sentence of the system instruction"
    return True, ""