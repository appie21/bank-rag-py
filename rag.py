"""Step 1: a Python port of the Kotlin chunker + two retrievers (keyword and meaning)."""
import re
from dataclasses import dataclass
from pathlib import Path

MAX_WORDS, OVERLAP = 80, 15


@dataclass
class Chunk:
    id: str
    doc: str
    heading: str
    text: str

    @property
    def indexed(self) -> str:          # what gets searched: heading is part of the evidence
        return f"{self.heading}. {self.text}"


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def chunk_doc(doc_id: str, title: str, text: str) -> list[Chunk]:
    out, heading, para = [], title, []

    def emit(paragraph: str):
        words = paragraph.split()
        if not words:
            return
        start = 0
        while True:
            end = min(start + MAX_WORDS, len(words))
            out.append(Chunk(f"{doc_id}#{len(out)}", doc_id, heading, " ".join(words[start:end])))
            if end == len(words):
                break
            start = end - OVERLAP

    def flush():
        emit(" ".join(para))
        para.clear()

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            heading = line[3:].strip()
        elif line.startswith("# "):
            pass                         # title line
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    return out


def load_chunks(folder="data/corpus") -> list[Chunk]:
    chunks = []
    for p in sorted(Path(folder).glob("*.md")):
        text = p.read_text(encoding="utf-8")
        first = next((l for l in text.splitlines() if l.startswith("# ")), p.stem)
        title = first[2:].strip() if first.startswith("# ") else p.stem
        chunks += chunk_doc(p.stem, title, text)
    return chunks


def load_cases(path):
    """Returns [(type, question, gold_phrase_or_None)]. gold '-' means out of scope."""
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t, q, _section, gold = line.split("\t")[:4]
        cases.append((t, q, None if gold.strip() == "-" else gold))
    return cases


class KeywordRetriever:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([self._tok(c.indexed) for c in chunks])

    @staticmethod
    def _tok(s):
        return re.findall(r"\w+", s.lower())

    def search(self, q, k=5):
        scores = self.bm25.get_scores(self._tok(q))
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]


class MeaningRetriever:
    def __init__(self, chunks, model_name="all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.E = self.model.encode([c.indexed for c in chunks], normalize_embeddings=True)

    def search(self, q, k=5):
        v = self.model.encode(q, normalize_embeddings=True)
        scores = self.E @ v                       # cosine, because both are normalised
        order = sorted(range(len(self.chunks)), key=lambda i: -scores[i])[:k]
        return [(self.chunks[i], float(scores[i])) for i in order]
