# Conversational RAG with RAGAS Evaluation

A production-shaped, full-stack **Retrieval-Augmented Generation** application:
upload PDFs (tables + optional image OCR), DOCX (tables), Excel, images (OCR),
TXT/MD, chat with your documents through a stateful
**LangGraph** pipeline grounded in **Pinecone** + open-source **BGE**
embeddings, and quantify quality with the **RAGAS** evaluation suite.

> Built as an AI-engineer portfolio piece. Every dependency is functional,
> not decorative.

---

## Architecture

```
                          ┌──────────────────────────┐
                          │       React + Vite       │
                          │   (chat · upload · eval) │
                          └──────────┬───────────────┘
                                     │ /api/* (axios)
                                     ▼
        ┌────────────────────────────────────────────────────────┐
        │                    FastAPI (async)                     │
        │   /api/upload     /api/chat        /api/evaluate       │
        └──────┬───────────────────┬───────────────────┬─────────┘
               │                   │                   │
               ▼                   ▼                   ▼
   ┌────────────────────┐  ┌──────────────┐  ┌──────────────────┐
   │ Document parser    │  │  LangGraph   │  │   RAGAS runner   │
   │ (PDF/DOCX/XLS+OCR) │  │  StateGraph  │  │ (faith/rel/p/r)  │
   │ → text splitter    │  │              │  │                  │
   └─────────┬──────────┘  └──────┬───────┘  └─────────┬────────┘
             │                    │                    │
             ▼                    ▼                    ▼
        ┌──────────────────────────────────┐   ┌──────────────┐
        │      BGE bge-small-en-v1.5       │   │   OpenAI     │
        │  (sentence-transformers, 384-d)  │   │   GPT-4o     │
        └────────────────┬─────────────────┘   └──────────────┘
                         │
                         ▼
               ┌────────────────────┐
               │ Pinecone serverless│
               │  cosine, namespace │
               │   per upload       │
               └────────────────────┘
```

LangGraph topology used for `/chat`:

```
START → retrieve → grade_documents → generate → END
```

* `retrieve` — embed the query (with the BGE instruction prefix), pull
  top-k from the upload's namespace.
* `grade_documents` — GPT-4o-mini scores each chunk YES/NO for relevance,
  in parallel.
* `generate` — GPT-4o composes the answer from filtered context + the
  trailing 5-turn chat history; emits cited sources.

---

## Tech stack

| Layer            | Tool                                              | Why |
|------------------|---------------------------------------------------|-----|
| API              | **FastAPI** (async)                               | Modern Python web standard, native pydantic + websockets-ready. |
| LLM              | **OpenAI GPT-4o** + **gpt-4o-mini** (grader)      | Highest-quality generation; cheap grader keeps costs bounded. |
| Embeddings       | **BAAI/bge-small-en-v1.5** via sentence-transformers | Open-source, 384-d, MTEB-strong. Uses BGE query-instruction prefix. |
| Vector DB        | **Pinecone** serverless                           | Namespace-isolated multi-tenant retrieval, cosine, no infra ops. |
| Orchestration    | **LangGraph** (`StateGraph`)                      | Stateful graph beats naive chains; future-proof for branching. |
| Loading/chunking | **LangChain** loaders + `RecursiveCharacterTextSplitter` | Battle-tested ingestion primitives. |
| Memory           | Last-N chat turns injected into graph state       | Simpler & more transparent than opaque memory objects. |
| Evaluation       | **RAGAS** 0.2.x                                    | Standard RAG quality framework: faithfulness, answer relevancy, context precision/recall. |
| Frontend         | **Vite + React 18 + TS** + **Tailwind v3**        | Modern stack, dark-mode-first UI, lucide icons. |

---

## Setup

### 0. Prerequisites

* Python **3.11+** (tested on 3.12)
* Node **18+**
* Pinecone account (free tier OK) and **OpenAI** API key
* **Tesseract OCR** for diagram/figure text and scans (macOS:
  `brew install tesseract`). **Diagrams are often vector graphics** (not embedded
  PNG/JPEG); this app **rasterizes each PDF page** when needed and runs OCR — same
  idea as `pdf_page_to_image` in a multimodal pipeline, **without** loading a vision LLM.
* If OCR “does nothing”, Cursor/GUI processes often **don’t inherit your shell PATH**.
  Set **`TESSERACT_CMD=/opt/homebrew/bin/tesseract`** (Apple Silicon) or
  **`/usr/local/bin/tesseract`** (Intel) in `.env`. Watch server logs on startup:
  you should see **`Tesseract OCR ready (...)`**.
* Set `DOCUMENT_OCR_ENABLED=false` to skip OCR (PDF text layer / DOCX / Excel still work).

### 1. Clone & enter

```bash
cd rag-eval-app
```

### 2. Backend — virtual env + install

```bash
python3 -m venv venv
source venv/bin/activate           # Windows: venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r backend/requirements.txt
```

**zsh:** Square brackets are globs. If you install extras by hand, quote them:

```bash
python -m pip install 'uvicorn[standard]'
```

Always prefer **`python -m pip`** and **`python -m uvicorn`** so you use the
venv’s packages even when pyenv shims shadow `pip` / `uvicorn`.

### 3. Environment variables

Copy the template and fill it in (the project root `.env` is also picked up):

```bash
cp .env.example .env
# edit .env with your OPENAI_API_KEY and PINECONE_API_KEY
```

| Variable              | Required | Default                  |
|-----------------------|----------|--------------------------|
| `OPENAI_API_KEY`      | yes      | —                        |
| `PINECONE_API_KEY`    | yes      | —                        |
| `OPENAI_CHAT_MODEL`   | no       | `gpt-4o`                 |
| `OPENAI_GRADER_MODEL` | no       | `gpt-4o-mini`            |
| `PINECONE_INDEX_NAME` | no       | `rag-eval-index`         |
| `PINECONE_CLOUD`      | no       | `aws`                    |
| `PINECONE_REGION`     | no       | `us-east-1`              |
| `HUGGINGFACE_MODEL`   | no       | `BAAI/bge-small-en-v1.5` |
| `EMBEDDING_DIMENSION` | no       | `384`                    |
| `CORS_ORIGINS`        | no       | `http://localhost:5173`  |
| `DOCUMENT_OCR_ENABLED`| no       | `true`                   |
| `TESSERACT_CMD`       | no       | *(auto: PATH + brew paths)* |
| `PDF_PAGE_RENDER_OCR` | no       | `true` — OCR **rasterized pages** for vector figures |
| `PDF_PAGE_OCR_DPI`    | no       | `200` (try `280` for tiny diagram fonts) |

### 4. Run the backend

From **`rag-eval-app/`** (parent of `backend/`), with venv activated:

```bash
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Or use the helper (same cwd + venv-safe):

```bash
chmod +x scripts/dev-backend.sh   # once
./scripts/dev-backend.sh
```

Or: `make run-backend` (after `make install-backend`).

The first request triggers the BGE model download (~130 MB). The Pinecone
index is created on startup if it doesn't exist (idempotent).

Health check:

```bash
curl http://localhost:8000/api/health
# {"status":"ok"}
```

### 5. Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. Vite proxies `/api/*` to the FastAPI server.

---

## API reference

### `POST /api/upload`

Multipart upload of a single document.

```bash
curl -F "file=@./paper.pdf" http://localhost:8000/api/upload
```

```json
{
  "namespace": "upload-7f3b9a1e2c4d",
  "filename": "paper.pdf",
  "chunks_indexed": 42,
  "bytes_processed": 481923
}
```

* Allowed extensions: `.pdf`, `.docx`, `.txt`, `.md`
* Max size: 25 MB
* Each upload returns a fresh **namespace** — pass it back to `/chat`.

### `POST /api/chat`

Conversational query against an upload's namespace.

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What does the paper claim about scaling?",
    "namespace": "upload-7f3b9a1e2c4d",
    "session_id": "8f0a1b…",
    "chat_history": []
  }'
```

```json
{
  "answer": "…grounded answer with [paper.pdf] citations…",
  "sources": [
    { "source": "paper.pdf", "page": 4, "score": 0.83, "snippet": "…" }
  ],
  "session_id": "8f0a1b…",
  "namespace": "upload-7f3b9a1e2c4d",
  "used_documents": 3
}
```

### `POST /api/evaluate`

Run RAGAS on a batch of (question, answer, contexts, ground_truth).

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -H "Content-Type: application/json" \
  -d '{
    "questions":   ["What is the warranty period?"],
    "answers":     ["The warranty covers 12 months."],
    "contexts":    [["The product warranty lasts twelve months from purchase."]],
    "ground_truths": ["12 months"]
  }'
```

```json
{
  "scores": {
    "faithfulness": 0.99,
    "answer_relevancy": 0.92,
    "context_precision": 0.88,
    "context_recall": 0.95
  },
  "relevancy_score": 0.93,
  "relevancy_breakdown": {
    "components": { "answer_relevancy": 0.92, "context_precision": 0.88, "faithfulness": 0.99 },
    "weights_applied": { "answer_relevancy": 0.45, "context_precision": 0.35, "faithfulness": 0.20 },
    "description": "Weighted blend of answer_relevancy …"
  },
  "per_sample": [
    { "index": 0, "scores": { "faithfulness": 0.99 }, "relevancy_score": 0.93 }
  ],
  "sample_count": 1,
  "metrics_used": ["faithfulness","answer_relevancy","context_precision","context_recall"]
}
```

If `ground_truths` is empty/blank, `context_recall` is skipped.

**`relevancy_score`** is a single 0–1 composite (default weights: 45% answer
relevancy, 35% context precision, 20% faithfulness; weights renormalize if a
metric is missing).

### `POST /api/evaluate/pipeline`

Runs the **live** LangGraph stack (retrieve → grade → generate) for each
question against a Pinecone **namespace**, then runs RAGAS on the produced
answers and graded-retrieval contexts. Response shape matches `/evaluate` plus
`per_question` (answers, retrieval counts, per-row relevancy).

```bash
curl -X POST http://localhost:8000/api/evaluate/pipeline \
  -H "Content-Type: application/json" \
  -d '{
    "namespace": "upload-7f3b9a1e2c4d",
    "questions": ["What is the warranty period?"],
    "ground_truths": ["12 months"],
    "session_id": "eval-1"
  }'
```

---

## How RAGAS evaluation works

RAGAS reframes RAG quality as four LLM-judged metrics:

* **Faithfulness** — Does the answer's content actually follow from the
  retrieved context? Measures hallucination.
* **Answer Relevancy** — Does the answer address the question (vs.
  rambling or off-topic)?
* **Context Precision** — Of the retrieved chunks, how many are
  actually useful for answering?
* **Context Recall** — Of the information in the *ground truth*, how
  much was actually retrieved? (Requires `ground_truths`.)

All four use an LLM judge (here: GPT-4o) with `text-embedding-3-small`
for similarity-based components. Scores are 0.0–1.0; higher is better.

---

## Engineering notes

1. **Namespace isolation.** Every upload gets its own Pinecone namespace
   (`upload-<uuid12>`). Chat queries restrict retrieval to that namespace,
   so multi-tenant data never bleeds.
2. **BGE query-instruction prefix.** Queries (only — not document chunks)
   are prefixed with `"Represent this sentence for searching relevant
   passages: "`. Without it BGE retrieval recall drops noticeably.
3. **Stateful pipeline via LangGraph.** Memory and grading live in graph
   state, not a hidden chain. Adding query-rewrite or self-correction
   later is just another node.
4. **Async throughout.** All endpoints are `async def`; embedding and
   Pinecone calls run in `asyncio.to_thread` so the event loop stays
   free.
5. **Idempotent index bootstrap.** `VectorStore` checks for the index on
   startup and creates it as serverless/cosine if missing. Safe to redeploy.
6. **Structured errors.** Every endpoint returns `{ "error": str,
   "detail": str }` with appropriate HTTP status codes (422 validation,
   413 payload too large, 500 internal).

---

## Project layout

```
rag-eval-app/
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── requirements.txt
│   ├── routers/   { chat.py · upload.py · evaluate.py }
│   ├── services/  { document_parser.py · embedder.py · vector_store.py
│   │              · rag_graph.py · evaluator.py }
│   └── models/    { chat.py · upload.py · evaluate.py }
├── frontend/
│   ├── index.html · vite.config.ts · tailwind.config.js
│   └── src/
│       ├── App.tsx · main.tsx · index.css
│       ├── api/client.ts
│       ├── components/  { ChatWindow · ChatInput · MessageBubble
│       │                · UploadZone · DocumentList · EvalPanel }
│       ├── hooks/  { useChat · useUpload }
│       └── types/index.ts
├── .env.example · .gitignore · README.md
```

---

## License

MIT — use freely, attribution appreciated.
