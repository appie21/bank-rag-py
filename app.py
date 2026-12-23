"""Run with:  uvicorn app:app --reload
Settings (environment variables):  REFUSE_BELOW (default 0.55)   SEARCH = meaning | hybrid   RETRIEVER = memory | pgvector"""
import os

from api import create_app
from hybrid import HybridRetriever
from rag import KeywordRetriever, MeaningRetriever, load_chunks


def build():
    chunks = load_chunks()
    keyword = KeywordRetriever(chunks)
    if os.getenv("RETRIEVER", "memory") == "pgvector":
        from store_pg import PgMeaningRetriever
        meaning = PgMeaningRetriever(chunks)
    else:
        meaning = MeaningRetriever(chunks)
    # MiniLM alone beat hybrid on the dev set, so it is the default. SEARCH=hybrid switches back.
    retriever = HybridRetriever(keyword, meaning) if os.getenv("SEARCH", "meaning") == "hybrid" else meaning
    return create_app(retriever, float(os.getenv("REFUSE_BELOW", "0.55")))


app = build()
