# LLM-learning

Hands-on learning repo for **vector databases, embeddings and semantic search**, building up to a RAG (Retrieval-Augmented Generation) retrieval layer on top of [Milvus](https://milvus.io/).

## Project Structure

```
LLM-learning/
├── begin/                      # Step 1: fundamentals & experiments
│   ├── main.py                 # Minimal Milvus semantic-search demo
│   └── benchmark.py            # FAISS index benchmark: FLAT vs IVF vs HNSW
└── milvus-service/             # Step 2: FastAPI vector search + RAG ingestion service
    ├── app/
    │   ├── config.py           # Env-based settings (Milvus URI, collection, model)
    │   ├── embedding.py        # SentenceTransformer embedding helpers
    │   ├── database.py         # Milvus schema, HNSW index, insert/search/delete
    │   ├── chunking.py         # Token-aware document chunking (LangChain splitter)
    │   ├── ingestion.py        # File -> chunks -> embeddings -> `document_chunks` collection
    │   └── main.py             # FastAPI app (REST endpoints)
    ├── documents/              # Sample docs for ingestion (backend-guide.md)
    ├── docker-compose.yml      # Milvus standalone + etcd + MinIO + Attu UI
    ├── requirements.txt
    └── test_*.py               # Manual scripts to try each step
```

## Tech Stack

| Component | Tool |
|-----------|------|
| Vector DB | Milvus 2.6 (standalone, Docker) |
| Milvus UI | Attu (`http://localhost:3000`) |
| Embeddings | `sentence-transformers` – `all-MiniLM-L6-v2` (384-dim) |
| Chunking | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`, token-counted) |
| API | FastAPI + Uvicorn |
| Benchmark | FAISS + NumPy |

## Modules

### 1. `begin/` – fundamentals

- **`main.py`** – connects to Milvus, embeds 5 short sentences, upserts them into a `documents` collection and runs a cosine-similarity search for *"How can I protect my API?"*.
- **`benchmark.py`** – 50k random 384-dim vectors, 100 queries, top-10. Compares search latency of **FLAT** (exact), **IVF** (`nlist=128`, `nprobe=16`) and **HNSW** (`M=16`, `efSearch=64`) and reports **Recall@10** of IVF/HNSW against FLAT ground truth.

### 2. `milvus-service/` – vector search service

**Collections**

| Collection | Fields | Index |
|------------|--------|-------|
| `knowledge_base` (configurable) | `id`, `content`, `category`, `embedding` | HNSW, COSINE (`M=16`, `efConstruction=200`) |
| `document_chunks` | `id`, `document_id`, `chunk_index`, `content`, `source`, `token_count`, `embedding` | HNSW, COSINE |

**REST API** (`app/main.py`)

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Status + list of collections |
| POST | `/documents` | Embed and insert `{content, category}` → returns `id` |
| POST | `/search` | Semantic search `{query, top_k=5, category?}` |
| DELETE | `/documents/{id}` | Delete a document |

**Ingestion pipeline** (`app/ingestion.py`)

```
file (.md/.txt) → chunk_document (token-based, default 200 tokens / 30 overlap)
               → generate_embeddings (normalized)
               → upsert into `document_chunks`
```

Chunk size is validated against the embedding model's max sequence length.

## Getting Started

### Prerequisites

- Python 3.10+
- Docker + Docker Compose

### 1. Start Milvus

```bash
cd milvus-service
docker compose up -d
```

| Service | URL |
|---------|-----|
| Milvus gRPC | `localhost:19530` |
| Milvus health | `http://localhost:9091/healthz` |
| Attu UI | `http://localhost:3000` |
| MinIO console | `http://localhost:9001` (minioadmin / minioadmin) |

Data persists in `milvus-service/volumes/` (git-ignored).

### 2. Install dependencies

```bash
cd milvus-service
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

For `begin/benchmark.py` also: `pip install faiss-cpu numpy`.

### 3. Configure (optional)

Create `milvus-service/.env`:

```env
MILVUS_URI=http://localhost:19530
COLLECTION_NAME=knowledge_base
EMBEDDING_MODEL=all-MiniLM-L6-v2
EMBEDDING_DIMENSION=384
```

All values have defaults, so `.env` is optional.

### 4. Run the API

```bash
cd milvus-service
uvicorn app.main:app --reload
```

Swagger docs: `http://localhost:8000/docs`

```bash
curl -X POST localhost:8000/documents -H 'Content-Type: application/json' \
  -d '{"content": "JWT is used for stateless auth", "category": "backend"}'

curl -X POST localhost:8000/search -H 'Content-Type: application/json' \
  -d '{"query": "How do I secure my API?", "top_k": 3}'
```

### 5. Try the scripts

Run from `milvus-service/` (so `app` is importable):

| Script | Purpose |
|--------|---------|
| `python test_connection.py` | Check Milvus connectivity, list collections |
| `python test_milvus.py` | Toy 3-dim vector insert + search |
| `python test_ingestion.py` | Chunk + ingest `documents/backend-guide.md` |
| `python test_chunk_search.py` | Semantic search over ingested chunks |

Run the `begin/` demos:

```bash
python begin/main.py        # needs Milvus running
python begin/benchmark.py
```

## Notes

- These `test_*.py` files are manual demo scripts, not a pytest suite.
- Next step: add an LLM generation step on top of chunk retrieval to complete the RAG loop.
