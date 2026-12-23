import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cache import MISS, CachedEncoder, CachedRetriever, SemanticCache, TTLCache, cache_key, index_version, normalize
from rag import Chunk


class FakeModel:
    def __init__(self):
        self.calls = 0

    def encode(self, text, **_):
        self.calls += 1
        return np.array([1.0, 0.0])


class FakeRetriever:
    def __init__(self):
        self.calls = 0
        self.chunks = [Chunk("fees#1", "fees", "Fees", "The fee is INR 300.")]

    def search(self, q, k=5):
        self.calls += 1
        return [(self.chunks[0], 0.9)][:k]


def test_normalize_joins_spelling_variants_but_keeps_numbers():
    assert normalize("  Card   FEE? ") == normalize("card fee")
    assert normalize("limit 500") != normalize("limit 5000")


def test_entry_expires_after_the_ttl():
    now = [0]
    c = TTLCache(ttl=10, clock=lambda: now[0])
    c.put("a", 1)
    now[0] = 9
    assert c.get("a") == 1
    now[0] = 10
    assert c.get("a") is MISS


def test_full_cache_drops_the_least_recently_used():
    c = TTLCache(max_items=2)
    c.put("a", 1)
    c.put("b", 2)
    c.get("a")
    c.put("c", 3)
    assert c.get("b") is MISS and c.get("a") == 1


def test_repeated_question_skips_the_model():
    m = FakeModel()
    e = CachedEncoder(m)
    e.encode("Card fee?")
    e.encode("card fee")
    assert m.calls == 1


def test_repeated_question_skips_the_search():
    r = FakeRetriever()
    c = CachedRetriever(r, "v1")
    assert c.search("Card fee?", 1) == c.search("card fee", 1)
    assert r.calls == 1 and c.cache.hit_rate() == 0.5


def test_editing_a_policy_changes_the_version_so_old_answers_are_not_reused():
    old = [Chunk("fees#1", "fees", "Fees", "The fee is INR 300.")]
    new = [Chunk("fees#1", "fees", "Fees", "The fee is INR 350.")]
    assert index_version(old) != index_version(new)
    assert cache_key("card fee", index_version(old)) != cache_key("card fee", index_version(new))


def test_two_users_never_share_a_personal_entry():
    c = TTLCache()
    c.put(cache_key("what is my balance", "v1", "user:1"), "INR 5,000")
    assert c.get(cache_key("what is my balance", "v1", "user:2")) is MISS
    assert c.get(cache_key("what is my balance", "v1")) is MISS


def test_semantic_cache_can_return_the_wrong_answer():
    vectors = {"debit card fee": np.array([1.0, 0.0]), "credit card fee": np.array([0.9, 0.436])}
    c = SemanticCache(vectors.__getitem__, threshold=0.85)
    c.put("debit card fee", "INR 300")
    assert c.get("credit card fee")[2] == "INR 300"      # similar words, wrong product
    c.threshold = 0.95
    assert c.get("credit card fee") is MISS
