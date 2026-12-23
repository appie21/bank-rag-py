"""Day 3: measure the caches.
  python eval_cache.py            speed of the two exact caches
  python eval_cache.py semantic   how often a 'similar enough' cache returns the WRONG answer"""
import random
import sys
import time

from cache import MISS, CachedEncoder, CachedRetriever, SemanticCache, index_version
from rag import load_cases, load_chunks, norm

REFUSE_BELOW = 0.55
ROUNDS = 3


def percentile(values, p):
    """The value that p percent of the calls were at or below (nearest-rank method)."""
    s = sorted(values)
    return s[max(0, -(-len(s) * p // 100) - 1)]


def time_calls(retriever, questions):
    out = []
    for q in questions:
        t = time.perf_counter()
        retriever.search(q, 1)
        out.append((time.perf_counter() - t) * 1000)
    return out


def speed(chunks, meaning, questions):
    model = meaning.model
    traffic = questions * ROUNDS
    random.Random(7).shuffle(traffic)
    meaning.search("warm up", 1)                         # the first call is always slow; do not count it

    print(f"{len(traffic)} calls: {len(questions)} questions, {ROUNDS} times each, shuffled\n")
    print(f"{'setup':24s} {'p50 ms':>8s} {'p95 ms':>8s} {'total ms':>9s} {'hit rate':>9s}")

    def row(name, retriever, cache):
        ms = time_calls(retriever, traffic)
        rate = f"{cache.hit_rate():.0%}" if cache else "-"
        print(f"{name:24s} {percentile(ms, 50):8.2f} {percentile(ms, 95):8.2f} {sum(ms):9.0f} {rate:>9s}")

    row("no cache", meaning, None)
    encoder = CachedEncoder(model)
    meaning.model = encoder
    row("embedding cache", meaning, encoder.cache)
    meaning.model = model
    cached = CachedRetriever(meaning, index_version(chunks))
    row("retrieval cache", cached, cached.cache)
    print(f"\nThe hit rate is {1 - 1 / ROUNDS:.0%} because every question is sent {ROUNDS} times. Real traffic will differ.")


def answer(retriever, q):
    """What the API would say: the passage text, or None for a refusal."""
    (chunk, score), = retriever.search(q, 1)
    return None if score < REFUSE_BELOW else chunk.text


def semantic_outcome(meaning, cases, threshold):
    """Send each question once. A hit is WRONG when the reused answer is not right for the new question."""
    cache = SemanticCache(lambda q: meaning.model.encode(q, normalize_embeddings=True), threshold)
    hits, wrong = 0, []
    for _t, q, gold in cases:
        found = cache.get(q)
        if found is MISS:
            cache.put(q, answer(meaning, q))
            continue
        hits += 1
        similarity, earlier, reused = found
        if reused is not None and (gold is None or norm(gold) not in norm(reused)):
            wrong.append((similarity, q, earlier))
    return hits, wrong


def semantic(meaning, dev):
    print(f"{len(dev)} dev questions, each sent once\n")
    print(f"{'threshold':>9s} {'reused':>7s} {'wrong answers':>14s}")
    for t in (0.70, 0.75, 0.80, 0.85, 0.90, 0.95):
        hits, wrong = semantic_outcome(meaning, dev, t)
        print(f"{t:9.2f} {hits:7d} {len(wrong):14d}")
    print("\nWrong reuses at 0.70 (new question  <-  the old question whose answer it got):")
    _hits, wrong = semantic_outcome(meaning, dev, 0.70)
    for similarity, q, earlier in sorted(wrong, reverse=True)[:6]:
        print(f"  {similarity:.2f}  {q}  <-  {earlier}")


if __name__ == "__main__":
    from rag import MeaningRetriever
    chunks = load_chunks()
    meaning = MeaningRetriever(chunks)
    if "semantic" in sys.argv:
        semantic(meaning, load_cases("data/dev.tsv"))
    else:
        speed(chunks, meaning, [q for _t, q, _g in load_cases("data/heldout.tsv")])
