"""Day 3: three caches. No heavy imports, so the tests run without a model.

EmbeddingCache   same question text  -> reuse its vector (skips the model)
RetrievalCache   same question text  -> reuse its search result (skips the model AND the search)
SemanticCache    SIMILAR question    -> reuse an old answer. Risky: it can return the wrong one."""
import hashlib
import re
import threading
import time
from collections import OrderedDict

MISS = object()


def normalize(question: str) -> str:
    """'  Card FEE? ' and 'card fee' share one entry. Keep numbers: 'limit 500' is not 'limit 5000'."""
    return re.sub(r"\s+", " ", question.lower()).strip().rstrip("?!. ")


def index_version(chunks, model_name="all-MiniLM-L6-v2") -> str:
    """A fingerprint of the documents. Edit one word in one policy and every old key stops matching."""
    h = hashlib.sha256(model_name.encode())
    for c in chunks:
        h.update(f"{c.id}|{c.heading}|{c.text}".encode())
    return h.hexdigest()[:12]


def cache_key(question: str, version: str, scope: str = "public") -> tuple:
    """scope is 'public' for policy answers. For anything personal use 'user:<id>', or do not cache."""
    return scope, version, normalize(question)


class TTLCache:
    """Forgets entries after ttl seconds, and drops the least recently used one when full."""

    def __init__(self, ttl=3600, max_items=1000, clock=time.monotonic):
        self.ttl, self.max_items, self.clock = ttl, max_items, clock
        self.items = OrderedDict()
        self.hits = self.misses = 0
        self.lock = threading.Lock()                     # FastAPI answers requests on several threads

    def get(self, key):
        with self.lock:
            entry = self.items.get(key)
            if entry is None or self.clock() >= entry[1]:
                self.items.pop(key, None)
                self.misses += 1
                return MISS
            self.items.move_to_end(key)
            self.hits += 1
            return entry[0]

    def put(self, key, value):
        with self.lock:
            self.items[key] = (value, self.clock() + self.ttl)
            self.items.move_to_end(key)
            if len(self.items) > self.max_items:
                self.items.popitem(last=False)

    def hit_rate(self):
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


class CachedEncoder:
    """Wraps the embedding model. Same encode() call, but a repeated question skips the model."""

    def __init__(self, model, cache=None):
        self.model, self.cache = model, cache or TTLCache(ttl=24 * 3600)

    def encode(self, text, **kwargs):
        if not isinstance(text, str):                    # a list of documents: never cached
            return self.model.encode(text, **kwargs)
        key = (normalize(text), tuple(sorted(kwargs.items())))
        vector = self.cache.get(key)
        if vector is MISS:
            vector = self.model.encode(text, **kwargs)
            self.cache.put(key, vector)
        return vector


class CachedRetriever:
    """Wraps any retriever. Same search(q, k), so the API does not need to change."""

    def __init__(self, inner, version, cache=None):
        self.inner, self.version, self.chunks = inner, version, inner.chunks
        self.cache = cache or TTLCache(ttl=3600)
        self.local = threading.local()                   # one value per thread, so requests cannot mix

    @property
    def last_hit(self):
        """Did this thread's latest search come from the cache? The request log uses it."""
        return getattr(self.local, "hit", None)

    def search(self, q, k=5):
        key = cache_key(q, self.version) + (k,)
        result = self.cache.get(key)
        self.local.hit = result is not MISS
        if result is MISS:
            result = tuple(self.inner.search(q, k))      # a tuple, so callers cannot edit the cached copy
            self.cache.put(key, result)
        return list(result)


class SemanticCache:
    """Reuses the value of the most similar earlier question, if it is similar enough."""

    def __init__(self, encode, threshold):
        self.encode, self.threshold = encode, threshold
        self.entries = []                                # (vector, question, value)

    def get(self, question):
        v = self.encode(question)
        best = max(((float(v @ e), q, value) for e, q, value in self.entries), default=None, key=lambda x: x[0])
        if best is None or best[0] < self.threshold:
            return MISS
        return best                                      # (similarity, earlier question, value)

    def put(self, question, value):
        self.entries.append((self.encode(question), question, value))
