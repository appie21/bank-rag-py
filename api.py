"""Day 2: the web API. No heavy imports here, so tests can use it with a fake retriever."""
import re
import time
from typing import Annotated, Optional

from fastapi import FastAPI
from pydantic import BaseModel, StringConstraints

REFUSAL = "I can't answer that from the bank's policy documents."
BLOCKED = "I can't help with that request."
INJECTION = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)"
    r"|system prompt|reveal your (prompt|instructions)|you are now",
    re.IGNORECASE,
)


class AskIn(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class AskOut(BaseModel):
    answer: str
    refused: bool
    reason: Optional[str] = None       # None, "low_score" or "blocked_input"
    citations: list[str] = []
    section: Optional[str] = None
    score: Optional[float] = None


def create_app(retriever, threshold: float, log=None) -> FastAPI:
    app = FastAPI(title="Bank policy RAG")

    @app.get("/health")
    def health():
        return {"ok": True, "threshold": threshold}

    @app.post("/ask", response_model=AskOut)
    def ask(body: AskIn):
        started, out = time.perf_counter(), None
        try:
            out = answer(body.question)
            return out
        finally:                                          # runs for answers, refusals and crashes
            if log:
                searched = out is not None and out.reason != "blocked_input"
                log.write(status="ok" if out else "error", ms=round((time.perf_counter() - started) * 1000, 3),
                          refused=out.refused if out else None, reason=out.reason if out else None,
                          score=out.score if out else None,
                          cache_hit=getattr(retriever, "last_hit", None) if searched else None,
                          tokens_in=0, tokens_out=0, cost_micros=0)      # no paid model yet

    def answer(q: str) -> AskOut:
        if INJECTION.search(q):                                   # the guard runs BEFORE any search
            return AskOut(answer=BLOCKED, refused=True, reason="blocked_input")
        (chunk, score), = retriever.search(q, 1)
        if score < threshold:                                     # the refusal gate
            return AskOut(answer=REFUSAL, refused=True, reason="low_score", score=round(score, 3))
        # Day 2 answers with the retrieved passage itself plus its id. No language model yet.
        return AskOut(answer=chunk.text, refused=False, citations=[chunk.id],
                      section=chunk.heading, score=round(score, 3))

    return app
