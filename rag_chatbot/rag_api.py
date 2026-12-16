import os
from google import genai
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, Response, Request
from pydantic import BaseModel, Field, field_validator
from contextlib import asynccontextmanager
from fastapi.responses import StreamingResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
import redis.asyncio as redis
import asyncio
import hashlib
from langsmith import wrappers, traceable
from rag_chatbot.rag_common import MODEL, SYSTEM_INSTRUCTION, K, STALE_TTL_S, REDIS_URL, log_llm_call, validate_output, index_copy_path, open_index_client
from rag_chatbot.fallback import stream_with_fallback
from redis import Redis as SyncRedis
from rq import Queue, Retry
from rq.job import Job
from rq.exceptions import NoSuchJobError
from google.genai import types

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

if os.getenv("FAKE_LLM") == "1":
    from rag_chatbot.fake_llm import FakeClient
    client = FakeClient()
else:
    client = wrappers.wrap_gemini(genai.Client(api_key=os.getenv("GOOGLE_API_KEY")))

RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "10"))   # per IP, 0 = off
DAILY_LLM_CAP = int(os.getenv("DAILY_LLM_CAP", "200"))            # questions/day, 0 = off
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", "8192"))   # POST bodies over this get 413
ALLOWED_ORIGINS = {o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()}
JOBS_ENABLED = os.getenv("JOBS_ENABLED", "1") == "1"
ENABLE_DOCS = os.getenv("ENABLE_DOCS", "1") == "1"

RATE_LIMIT_MESSAGE = "Too many requests. Please wait a minute and try again."
DAILY_LIMIT_MESSAGE = "The demo has reached its daily limit. Please try again tomorrow."

r = redis.Redis.from_url(REDIS_URL, decode_responses=True)

# RQ needs a sync connection WITHOUT decode_responses (it stores binary job data).
rq_conn = SyncRedis.from_url(REDIS_URL)
task_queue = Queue("llm", connection=rq_conn)
MAX_QUEUE_DEPTH = int(os.getenv("MAX_QUEUE_DEPTH", "10"))   # 5 RPM x 2 min tolerable wait, measured in run D
enqueue_lock = asyncio.Lock()
# String path: the API never imports the worker module (which imports this file).
JOB_FUNC = "rag_chatbot.worker_tasks.answer_question"

# Cache keys are namespaced and versioned: rag:<CACHE_VERSION>:<fingerprint>:<question>.
# The fingerprint changes automatically when MODEL or SYSTEM_INSTRUCTION change, so stale
# answers are never served after those edits. CACHE_VERSION covers what the fingerprint
# can't see (retrieval k, chunk size, prompt template, source PDF): bump it by hand.
CACHE_VERSION = "v2"
_CACHE_FINGERPRINT = hashlib.sha256(f"{MODEL}|{SYSTEM_INSTRUCTION}".encode()).hexdigest()[:8]


def make_cache_key(question_text):
    """Normalised, namespaced Redis key for a question."""
    return f"rag:{CACHE_VERSION}:{_CACHE_FINGERPRINT}:{question_text.lower()}"


def make_stale_key(question_text):
    """Long-lived 'last known good' copy, only read when every model tier has failed."""
    return f"rag:stale:{CACHE_VERSION}:{_CACHE_FINGERPRINT}:{question_text.lower()}"


FALLBACK_NOTICE = "(Answered by a backup model because the primary is unavailable.)\n\n"
STALE_NOTICE = "(Served from a saved answer; the live service is degraded.)\n\n"
DEGRADED_MESSAGE = ("The service is temporarily degraded and I can't answer this "
                    "question right now. Please try again in a few minutes.")

# asyncio only keeps weak references to tasks, so a fire-and-forget cache write
# can be garbage-collected before it finishes. Hold a strong reference until done.
background_tasks = set()


def load_and_chunk_pdf():
    loader = PyPDFLoader(os.path.join(BASE_DIR, "documents", "2026-rules-of-tennis-english.pdf"))
    docs = loader.load()[6:]
    return chunk_document(docs)

@asynccontextmanager
async def lifespan(app: FastAPI):
    kw = r.connection_pool.connection_kwargs
    print(
        f"[config] redis={kw.get('host')}:{kw.get('port')}/{kw.get('db')} "
        f"rate_limit={RATE_LIMIT_PER_MIN} daily_cap={DAILY_LLM_CAP} max_body={MAX_BODY_BYTES} "
        f"jobs={JOBS_ENABLED} fake_llm={os.getenv('FAKE_LLM')}",
        flush=True,
    )
    index_path = index_copy_path()   # a temporary copy, so the committed index stays unchanged
    print(f"[index] opened {index_path}", flush=True)
    chromadb_client = open_index_client(index_path)
    try:
        app.state.collection = chromadb_client.get_collection("tennis_rules")
        print("Loaded existing collection\n")
    except Exception:
        if os.getenv("ALLOW_INDEX_BUILD", "1") != "1":
            raise RuntimeError(
                "Index missing and ALLOW_INDEX_BUILD is off. "
                "Run: python -m rag_chatbot.build_index"
            )
        app.state.collection = load_or_build_collection(chromadb_client, load_and_chunk_pdf())
    yield
    if background_tasks:
        await asyncio.gather(*background_tasks, return_exceptions=True)
    app.state.collection = None

app = FastAPI(
    lifespan=lifespan,
    docs_url="/docs" if ENABLE_DOCS else None,
    redoc_url=None,
    openapi_url="/openapi.json" if ENABLE_DOCS else None,
)

# Reject oversized POSTs before the body is read. FastAPI's 422 echoes the
# submitted text back, so a huge body would be reflected in full otherwise.
# Limitation: chunked uploads with no Content-Length header are not caught here.
@app.middleware("http")
async def limit_body_size(request: Request, call_next):
    if request.method == "POST":
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse({"detail": "Request body too large."}, status_code=413)
    return await call_next(request)

# Now reachable via http://localhost:8000/static/websocket_client.html
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")

def chunk_document(document):
    """Split a document into chunks for embedding."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=50,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(document)
    print(f"Total chunks: {len(chunks)}")
    return chunks

@traceable(run_type="embedding", name="embed_text")
def embed_text(text): 
    """Embed a string using Gemini and return a list of floats."""
    result = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

def embed_and_store(chunks, chromadb_client):
    """Embed each document chunk and store in ChromaDB with metadata.

    If embedding fails part way (quota, network, Ctrl-C), delete the half-built
    collection so the next run rebuilds it instead of silently serving a
    partial index via get_collection().
    """
    collection = chromadb_client.create_collection("tennis_rules")

    try:
        for i, chunk in enumerate(chunks):
            print(f"Embedding chunk {i + 1}/{len(chunks)}...")
            embedding = embed_text(chunk.page_content)
            collection.add(
                ids=[f"chunk_{i}"],
                embeddings=[embedding],
                documents=[chunk.page_content],
                metadatas=[{"page": chunk.metadata.get("page")}]
            )
            time.sleep(0.7)
    except BaseException:
        print("Embedding failed - removing partial collection so the next run rebuilds it")
        chromadb_client.delete_collection("tennis_rules")
        raise

    print(f'Stored {len(chunks)} chunks')
    return collection

def load_or_build_collection(chromadb_client, chunks):
    """Load existing ChromaDB collection or build a new one if it doesn't exist."""
    try:
        collection = chromadb_client.get_collection("tennis_rules")
        print("Loaded existing collection\n")
        return collection
    except Exception:
        print("No existing collection found — building now...")
        return embed_and_store(chunks, chromadb_client)

@traceable(run_type="retriever", name="retrieve_chunks")
def find_relevant_chunks(question, collection, n_results=K):
    """For an embedded question query the ChromaDB collection and return the n top results.

    Sync version, kept for the CLI and eval_rag.py. Async routes should use
    find_relevant_chunks_async instead.
    """
    question_embedding = embed_text(question)
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=n_results
    )
    return results['documents'][0]

def build_prompt(context, question):
    """Format retrieved context and question into a prompt for the LLM."""
    context_str = "\n\n".join(context)
    return f"""
    Context: {context_str}
    
    Question: {question}"""

async def embed_text_async(text): 
    """Embed a string using Gemini and return a list of floats."""
    result = await client.aio.models.embed_content(
        model="gemini-embedding-001",
        contents=text
    )
    return result.embeddings[0].values

# Traced like the sync version so the trace tree keeps its retrieve_chunks run.
@traceable(run_type="retriever", name="retrieve_chunks")
async def find_relevant_chunks_async(question, collection, n_results=K):
    """Async retrieval: async embed, then the Chroma query off the event loop."""
    question_embedding = await embed_text_async(question)
    results = await asyncio.to_thread(
        collection.query,
        query_embeddings=[question_embedding],
        n_results=n_results,
    )
    return results['documents'][0]

def _cache_in_background(key, value, ex):
    """Fire-and-forget Redis write, with a strong reference held until it finishes."""
    task = asyncio.create_task(r.set(key, value, ex=ex))
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)

@traceable(name="rag_request")
async def generate_tokens(question):
    cache_key = make_cache_key(question.content)
    cache_response = await r.get(cache_key)
    if cache_response:
        yield cache_response
        return
    if not await within_daily_cap():
        yield DAILY_LIMIT_MESSAGE
        return
    request_start = time.perf_counter()   # whole request, used by the stale/degraded log

    # Retrieval uses the same Gemini API, so an outage can take it down too.
    # Treat that like "all tiers failed" and go to the stale cache.
    prompt = None
    try:
        context = await find_relevant_chunks_async(question.content, app.state.collection, K)
        prompt = build_prompt(context, question.content)
    except Exception as e:
        print(f"[retrieval failed: {type(e).__name__}: {e}]")

    start = time.perf_counter()           # generation only: ttft_s and latency_s measure from here
    first_token_at = None
    last_chunk = None
    served_tier = None
    served_model = None
    midstream_failed = False
    chunks = []

    if prompt is not None:
        try:
            async for tier, model, chunk in stream_with_fallback(client, prompt):
                last_chunk = chunk
                if not chunk.text:
                    continue
                if first_token_at is None:
                    first_token_at = time.perf_counter()
                    served_tier, served_model = tier, model
                    if tier > 0:
                        yield FALLBACK_NOTICE  # shown to the user, never cached
                yield chunk.text
                chunks.append(chunk.text)
        except Exception as e:
            if first_token_at is None:
                raise  # non-fallback-worthy error before any output: a real bug
            # Committed to a tier and the stream broke part way: end it, log it, don't cache it.
            midstream_failed = True
            print(f"[stream failed mid-response on tier {served_tier}: {type(e).__name__}: {e}]")

    # Every tier failed (or retrieval did): stale cache, then a fixed degraded message.
    if first_token_at is None:
        stale = await r.get(make_stale_key(question.content))
        answer = (STALE_NOTICE + stale) if stale else DEGRADED_MESSAGE
        yield answer
        log_llm_call(
            source="api_output", model=None, question=question.content,
            prompt=prompt, response=answer,
            latency_s=time.perf_counter() - request_start,
            tier="stale" if stale else "degraded",
        )
        return

    chunks_string = "".join(chunks)
    guardrail_ok, guardrail_reason = validate_output(chunks_string)
    if not guardrail_ok:
        print(f"[guardrail failed: {guardrail_reason}]")

    # Structured log of every real LLM call: prompt, response, latency, tokens, tier.
    # usage_metadata arrives on the final streamed chunk.
    log_llm_call(
        source="api_output",
        model=served_model,
        question=question.content,
        prompt=prompt,
        response=chunks_string,
        latency_s=time.perf_counter() - start,
        ttft_s=first_token_at - start,
        usage=getattr(last_chunk, "usage_metadata", None),
        tier=served_tier,
        guardrail=None if guardrail_ok else guardrail_reason
    )

    # Cache only complete, primary-tier answers. A backup-model answer must not be
    # frozen as if it were the primary's, and partial/empty responses are never cached.
    if chunks_string and served_tier == 0 and not midstream_failed and guardrail_ok:
        _cache_in_background(cache_key, chunks_string, 6000)
        _cache_in_background(make_stale_key(question.content), chunks_string, STALE_TTL_S)

# HEAD as well as GET: FastAPI's @app.get doesn't answer HEAD (405), and curl -I sends HEAD.
@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def root():
    return RedirectResponse("/static/websocket_client.html", status_code=307)

@app.get("/health")
async def health():
    return {"status": "ok"}

class Question(BaseModel):
    content: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    @field_validator("content")
    @classmethod
    def strip_and_check(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("content cannot be empty or whitespace only")
        return v

# HTTP chunked streaming
@app.post("/output", response_class=StreamingResponse)
async def content_output(question: Question, request: Request):
    if not await within_ip_limit(client_ip(request)):
        raise HTTPException(status_code=429, detail=RATE_LIMIT_MESSAGE, headers={"Retry-After": "60"})
    return StreamingResponse(generate_tokens(question), media_type="text/plain")

MAX_HISTORY_TURNS = 10   # question/answer pairs kept per connection

def _turn(role, text):
    return types.Content(role=role, parts=[types.Part(text=text)])

# Websocket streaming
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    origin = websocket.headers.get("origin")
    if ALLOWED_ORIGINS and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    ip = client_ip(websocket)
    history = []
    try:
        while True:
            question = (await websocket.receive_text()).strip()
            if not question:
                continue
            if len(question) > MAX_QUESTION_CHARS:
                await websocket.send_text(f"Question too long (max {MAX_QUESTION_CHARS} characters).")
                continue
            if not await within_ip_limit(ip):
                await websocket.send_text(RATE_LIMIT_MESSAGE)
                continue
            if not await within_daily_cap():
                await websocket.send_text(DAILY_LIMIT_MESSAGE)
                continue
            if history:
                previous_question = history[-2].parts[0].text
                current_chunks = await find_relevant_chunks_async(question, app.state.collection, K)
                previous_chunks = await find_relevant_chunks_async(previous_question, app.state.collection, 3)
                context = list(dict.fromkeys(current_chunks + previous_chunks))   # dedupe, keep order
            else:
                context = await find_relevant_chunks_async(question, app.state.collection, K)
            prompt = build_prompt(context, question)
            start = time.perf_counter()
            first_token_at = None
            last_chunk = None
            parts = []

            stream = await client.aio.models.generate_content_stream(
                model=MODEL,
                config={"system_instruction": SYSTEM_INSTRUCTION},
                contents=history + [_turn("user", prompt)],
            )
            async for chunk in stream:
                last_chunk = chunk
                if chunk.text:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    parts.append(chunk.text)
                    await websocket.send_text(chunk.text)

            response_text = "".join(parts)
            guardrail_ok, guardrail_reason = validate_output(response_text)
            if guardrail_ok:
                # Store the bare question, not the prompt with its context.
                history += [_turn("user", question), _turn("model", response_text)]
                history = history[-2 * MAX_HISTORY_TURNS:]
            else:
                print(f"[guardrail failed on /ws: {guardrail_reason}]")
                history = []   # drop the poisoned history, as the old chat reset did
            print(f"[ws history turns: {len(history) // 2}]")

            log_llm_call(
                source="api_ws",
                model=MODEL,
                question=question,
                prompt=prompt,
                response=response_text,
                latency_s=time.perf_counter() - start,
                ttft_s=(first_token_at - start) if first_token_at else None,
                usage=getattr(last_chunk, "usage_metadata", None),
                guardrail=None if guardrail_ok else guardrail_reason,
            )
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")

# Queued path: non-streaming, rate-limited, retryable. RQ's client is sync, so
# every call goes through asyncio.to_thread to keep the event loop free.
@app.post("/jobs", status_code=202)
async def create_job(question: Question, response: Response):
    if not JOBS_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")
    cached = await r.get(make_cache_key(question.content))
    if cached:                               # cache hits never touch the queue
        response.status_code = 200
        return {"job_id": None, "status": "finished",
                "result": {"answer": cached, "tier": 0, "cached": True}}
    async with enqueue_lock:
        depth = await asyncio.to_thread(len, task_queue)
        if depth >= MAX_QUEUE_DEPTH:
            raise HTTPException(status_code=503, detail="Queue is full, try again shortly.",
                                headers={"Retry-After": "30"})
        job = await asyncio.to_thread(
            task_queue.enqueue, JOB_FUNC, question.content,
            job_timeout=300, result_ttl=3600, failure_ttl=86400,
            retry=Retry(max=2, interval=[15, 45]),
        )
    return {"job_id": job.id, "status": "queued"}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    if not JOBS_ENABLED:
        raise HTTPException(status_code=404, detail="Not found")
    try:
        job = await asyncio.to_thread(Job.fetch, job_id, connection=rq_conn)
    except NoSuchJobError:
        raise HTTPException(status_code=404, detail="Job not found (unknown ID, or its result expired).")
    status = await asyncio.to_thread(job.get_status)
    status = getattr(status, "value", status)
    body = {"job_id": job.id, "status": status}
    if status == "finished":
        body["result"] = job.result
    elif status == "failed":
        print(f"[job {job.id} failed]\n{job.exc_info}")      # detail stays server-side
        body["error"] = "The answer could not be generated. Please try again later."
    elif status == "queued":
        body["position"] = await asyncio.to_thread(job.get_position)
    return body

def client_ip(conn):          # works for Request and WebSocket
    forwarded = conn.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[-1].strip()   # last entry is the one the platform appends
    return conn.client.host if conn.client else "unknown"

async def within_ip_limit(ip):
    if RATE_LIMIT_PER_MIN <= 0:
        return True
    key = f"limit:ip:{ip}:{int(time.time() // 60)}"
    n = await r.incr(key)
    if n == 1:
        await r.expire(key, 120)
    return n <= RATE_LIMIT_PER_MIN

async def within_daily_cap():
    if DAILY_LLM_CAP <= 0:
        return True
    key = f"limit:daily:{time.strftime('%Y-%m-%d', time.gmtime())}"
    n = await r.incr(key)
    if n == 1:
        await r.expire(key, 172800)
    return n <= DAILY_LLM_CAP