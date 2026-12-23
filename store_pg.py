"""Day 2: keep the chunk embeddings in Postgres with the pgvector extension.
  python store_pg.py      fills the table (run it again after you change the corpus)"""
import os

import psycopg
from pgvector.psycopg import register_vector

from rag import Chunk, load_chunks

# These are local test values that match docker-compose.yml. Never reuse them anywhere real.
DSN = os.getenv("DATABASE_URL", "postgresql://rag:dev@localhost:5433/ragdb")


def connect():
    with psycopg.connect(DSN, autocommit=True) as c:               # the extension must exist first
        c.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn = psycopg.connect(DSN, autocommit=True)
    register_vector(conn)                                          # lets us pass numpy arrays
    return conn


def init_schema(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS chunks (
        id text PRIMARY KEY, doc text NOT NULL, heading text NOT NULL, body text NOT NULL,
        embedding vector(384) NOT NULL)""")
    # An approximate-nearest-neighbour index. With 30 rows Postgres will not use it; it matters at
    # tens of thousands of rows. Cosine distance is the same measure as your in-memory search.
    conn.execute("CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops)")


def ingest():
    from sentence_transformers import SentenceTransformer
    chunks = load_chunks()
    E = SentenceTransformer("all-MiniLM-L6-v2").encode([c.indexed for c in chunks], normalize_embeddings=True)
    conn = connect()
    init_schema(conn)
    for c, e in zip(chunks, E):
        conn.execute(
            """INSERT INTO chunks (id, doc, heading, body, embedding) VALUES (%s, %s, %s, %s, %s)
               ON CONFLICT (id) DO UPDATE SET doc = EXCLUDED.doc, heading = EXCLUDED.heading,
               body = EXCLUDED.body, embedding = EXCLUDED.embedding""",
            (c.id, c.doc, c.heading, c.text, e))
    conn.execute("DELETE FROM chunks WHERE id <> ALL(%s)", ([c.id for c in chunks],))   # drop stale rows
    n = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    print(f"{n} chunks stored in Postgres (expected {len(chunks)})")


class PgMeaningRetriever:
    """Same interface as MeaningRetriever, but the vectors live in Postgres."""

    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.conn = connect()
        try:
            n = self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
        except psycopg.errors.UndefinedTable:
            n = -1
        if n != len(chunks):
            raise RuntimeError(f"chunks table has {n} rows, expected {len(chunks)}. Run: python store_pg.py")

    def search(self, q, k=5):
        v = self.model.encode(q, normalize_embeddings=True)
        rows = self.conn.execute(
            """SELECT id, doc, heading, body, 1 - (embedding <=> %s) AS cosine
               FROM chunks ORDER BY embedding <=> %s LIMIT %s""", (v, v, k)).fetchall()
        return [(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in rows]


if __name__ == "__main__":
    ingest()
