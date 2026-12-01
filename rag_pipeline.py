"""
Minimal end-to-end RAG pipeline: PostgreSQL (pgvector) + Gemini.

Steps covered:
  1. Load documents      2. Chunk (with overlap)    3. Embed
  4. Store in Postgres   5. Hybrid retrieval         6. Grounded generation

Usage:
  python rag_pipeline.py ingest ./docs          # index .txt / .md files
  python rag_pipeline.py ask "your question"    # retrieve + answer with citations
"""
import os
import sys
from pathlib import Path

import numpy as np
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pgvector.psycopg import register_vector
from google import genai
from google.genai import types

# ---------------------------------------------------------------- config
DB_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/ragdb")

EMBED_MODEL = "gemini-embedding-001"   # check docs if the name changes
EMBED_DIM = 768                        # default is 3072; pgvector HNSW supports max 2000 dims
GEN_MODEL = os.getenv("GEN_MODEL", "gemini-2.5-flash")  # use any current Gemini model

CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between neighbouring chunks
TOP_K = 5              # chunks sent to the LLM
CANDIDATES = 20        # candidates fetched per retriever before fusion

# Reads GOOGLE_API_KEY (Gemini API), or the Vertex AI env vars:
#   GOOGLE_GENAI_USE_VERTEXAI=True, GOOGLE_CLOUD_PROJECT, GOOGLE_CLOUD_LOCATION
client = genai.Client(http_options=types.HttpOptions(api_version="v1beta"))


# ---------------------------------------------------------------- database
def get_conn() -> psycopg.Connection:
    conn = psycopg.connect(DB_URL, autocommit=True)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    register_vector(conn)
    return conn


def init_db(conn: psycopg.Connection) -> None:
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS chunks (
            id          BIGSERIAL PRIMARY KEY,
            source      TEXT NOT NULL,
            chunk_index INT  NOT NULL,
            content     TEXT NOT NULL,
            metadata    JSONB DEFAULT '{{}}',
            embedding   vector({EMBED_DIM}),
            tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            UNIQUE (source, chunk_index)
        )
    """)
    # Approximate nearest-neighbour index for vector search (cosine distance)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS chunks_embedding_idx "
        "ON chunks USING hnsw (embedding vector_cosine_ops)"
    )
    # Full-text index for keyword search
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv)")


# ---------------------------------------------------------------- 1-2. load + chunk
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Sliding-window chunker that prefers to break on whitespace."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            if space > start + size // 2:
                end = space
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------------------------------------------------------------- 3. embed
def embed(texts: list[str], task_type: str) -> list[np.ndarray]:
    """task_type: RETRIEVAL_DOCUMENT for chunks, RETRIEVAL_QUERY for questions."""
    vectors: list[np.ndarray] = []
    for i in range(0, len(texts), 100):  # the API limits inputs per request
        batch = texts[i : i + 100]
        resp = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBED_DIM,
            ),
        )
        vectors.extend(np.array(e.values, dtype=np.float32) for e in resp.embeddings)
    return vectors


# ---------------------------------------------------------------- 4. ingest
def ingest(folder: str) -> None:
    conn = get_conn()
    init_db(conn)
    files = [p for p in Path(folder).rglob("*") if p.suffix.lower() in {".txt", ".md"}]
    if not files:
        print(f"No .txt or .md files found in {folder}")
        return

    for path in files:
        chunks = chunk_text(path.read_text(encoding="utf-8", errors="ignore"))
        if not chunks:
            continue
        vectors = embed(chunks, "RETRIEVAL_DOCUMENT")
        rows = [
            (path.name, i, chunk, Jsonb({"path": str(path)}), vec)
            for i, (chunk, vec) in enumerate(zip(chunks, vectors))
        ]
        with conn.cursor() as cur:
            cur.execute("DELETE FROM chunks WHERE source = %s", (path.name,))  # re-index safely
            cur.executemany(
                "INSERT INTO chunks (source, chunk_index, content, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s)",
                rows,
            )
        print(f"Indexed {path.name}: {len(chunks)} chunks")


# ---------------------------------------------------------------- 5. hybrid retrieval
HYBRID_SQL = """
WITH vector_hits AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> %(qvec)s) AS rank
    FROM chunks
    ORDER BY embedding <=> %(qvec)s
    LIMIT %(n)s
),
keyword_hits AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS rank
    FROM chunks, websearch_to_tsquery('english', %(qtext)s) AS q
    WHERE tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC
    LIMIT %(n)s
)
SELECT c.id, c.source, c.chunk_index, c.content,
       COALESCE(1.0 / (60 + v.rank), 0) + COALESCE(1.0 / (60 + k.rank), 0) AS score
FROM chunks c
LEFT JOIN vector_hits  v ON v.id = c.id
LEFT JOIN keyword_hits k ON k.id = c.id
WHERE v.id IS NOT NULL OR k.id IS NOT NULL
ORDER BY score DESC
LIMIT %(k)s
"""
# Reciprocal Rank Fusion (RRF): score = sum(1 / (60 + rank)) across retrievers.
# It merges the vector ranking and keyword ranking without needing comparable scores.


def retrieve(conn: psycopg.Connection, question: str, qvec: np.ndarray) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            HYBRID_SQL,
            {"qvec": qvec, "qtext": question, "n": CANDIDATES, "k": TOP_K},
        )
        return cur.fetchall()


# ---------------------------------------------------------------- 6. generation
SYSTEM_PROMPT = (
    "You answer questions using ONLY the provided context. "
    "If the answer is not in the context, say: \"I don't know based on the provided documents.\" "
    "Cite the sources you used like [1], [2]. Be concise."
)


def ask(question: str) -> None:
    conn = get_conn()
    qvec = embed([question], "RETRIEVAL_QUERY")[0]
    hits = retrieve(conn, question, qvec)
    if not hits:
        print("No relevant chunks found. Did you run ingest?")
        return

    context = "\n\n".join(
        f"[{i}] (source: {h['source']}, chunk {h['chunk_index']})\n{h['content']}"
        for i, h in enumerate(hits, 1)
    )
    prompt = f"{SYSTEM_PROMPT}\n\nContext:\n{context}\n\nQuestion: {question}"

    resp = client.models.generate_content(
    model=GEN_MODEL,
    contents=prompt,
    config=types.GenerateContentConfig(temperature=0.2),
)

    print("\nANSWER:\n" + (resp.text or ""))
    print("\nSOURCES:")
    for i, h in enumerate(hits, 1):
        print(f"  [{i}] {h['source']} (chunk {h['chunk_index']}, score {h['score']:.4f})")


# ---------------------------------------------------------------- CLI
if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "ingest":
        ingest(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "ask":
        ask(" ".join(sys.argv[2:]))
    else:
        print(__doc__)
