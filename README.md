# Hybrid RAG Pipeline

A minimal, end-to-end Retrieval-Augmented Generation (RAG) pipeline built on **PostgreSQL (pgvector)** and **Google Gemini**. It indexes your `.txt` and `.md` documents, retrieves relevant chunks with **hybrid search** (vector + keyword, merged with Reciprocal Rank Fusion), and generates answers grounded in those chunks, with citations.

## Features

- **Document ingestion:** recursively loads `.txt` and `.md` files from a folder
- **Overlapping chunking:** sliding-window chunker that prefers to break on whitespace (800 chars, 150 overlap)
- **Gemini embeddings:** `gemini-embedding-001` with separate task types for documents and queries, batched 100 inputs per request
- **pgvector storage:** HNSW index (cosine distance) for fast approximate nearest-neighbour search
- **Hybrid retrieval:** combines semantic search with PostgreSQL full-text search (`tsvector` + GIN index)
- **Reciprocal Rank Fusion (RRF):** merges both rankings without needing comparable scores
- **Grounded generation:** answers only from retrieved context, cites sources like `[1]`, `[2]`, and says it doesn't know when the answer isn't in the documents
- **Safe re-indexing:** re-ingesting a file replaces its old chunks

## How It Works

```
Documents → Chunk → Embed → Store (pgvector)
                                  │
Question → Embed ─┬─ Vector search  ─┐
                  └─ Keyword search ─┴─ RRF fusion → Top-K chunks → Gemini → Answer + sources
```

1. **Load:** read `.txt` and `.md` files
2. **Chunk:** split text into overlapping chunks
3. **Embed:** generate 768-dimensional embeddings with Gemini
4. **Store:** insert chunks, metadata, and vectors into PostgreSQL
5. **Retrieve:** fetch 20 candidates from each retriever and fuse them into the top 5
6. **Generate:** send the question and context to Gemini and print the answer with sources

## Tech Stack

- Python 3.10+
- PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension
- Google Gemini via the `google-genai` SDK (Gemini API or Vertex AI)
- `psycopg` (v3), `pgvector`, `numpy`

## Project Structure

```
hybrid-rag-pipeline/
├── rag_pipeline.py     # Ingestion, retrieval, and generation
├── requirements.txt
└── docs/               # Your .txt / .md files to index
```

## Setup

### 1. Clone and install

```bash
git clone https://github.com/MuhammadAzlan/hybrid-rag-pipeline.git
cd hybrid-rag-pipeline
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
numpy
psycopg[binary]
pgvector
google-genai
```

### 2. Start PostgreSQL with pgvector

```bash
docker run -d --name ragdb \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=ragdb \
  -p 5432:5432 \
  pgvector/pgvector:pg16
```

The script runs `CREATE EXTENSION IF NOT EXISTS vector` and creates the table and indexes automatically on first ingest.

### 3. Configure environment variables

**Option A: Gemini API**

```bash
export GOOGLE_API_KEY="your-api-key"
```

**Option B: Vertex AI**

```bash
export GOOGLE_GENAI_USE_VERTEXAI=True
export GOOGLE_CLOUD_PROJECT="your-project-id"
export GOOGLE_CLOUD_LOCATION="us-central1"
```

**Optional:**

```bash
export DATABASE_URL="postgresql://postgres:postgres@localhost:5432/ragdb"
export GEN_MODEL="gemini-2.5-flash"
```

## Usage

**Index your documents:**

```bash
python rag_pipeline.py ingest ./docs
# Indexed handbook.md: 14 chunks
```

**Ask a question:**

```bash
python rag_pipeline.py ask "What is the refund policy?"
```

Example output:

```
ANSWER:
Refunds are available within 30 days of purchase [1].

SOURCES:
  [1] handbook.md (chunk 3, score 0.0328)
```

## Configuration

| Setting | Default | Description |
|---|---|---|
| `EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBED_DIM` | `768` | Vector size (pgvector HNSW supports up to 2000) |
| `GEN_MODEL` | `gemini-2.5-flash` | Generation model (env override) |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between neighbouring chunks |
| `TOP_K` | `5` | Chunks sent to the LLM |
| `CANDIDATES` | `20` | Candidates per retriever before fusion |

## Limitations and Next Steps

- Supports only `.txt` and `.md` files (PDF and DOCX loaders are a natural next step)
- Command-line only; a FastAPI wrapper and Cloud Run deployment are planned
- No automated evaluation of retrieval or answer quality yet

## Author

Muhammad Yosuf Azlan, [GitHub](https://github.com/MuhammadAzlan)
