"""Run with:  uvicorn app:app --reload
Settings (environment variables):  REFUSE_BELOW (default 0.55)   SEARCH = meaning | hybrid   RETRIEVER = memory | pgvector
CACHE = on | off (default on; repeated questions reuse the search result for an hour)
LOG_FILE = logs/requests.jsonl (one line per request, never the question)"""
import os

from api import create_app
from cache import CachedRetriever, index_version
from hybrid import HybridRetriever
from monitor import RequestLog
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
    if os.getenv("CACHE", "on") == "on":
        retriever = CachedRetriever(retriever, index_version(chunks))
    return create_app(retriever, float(os.getenv("REFUSE_BELOW", "0.55")),
                      RequestLog(os.getenv("LOG_FILE", "logs/requests.jsonl")))


app = build()
