"""Day 2: hybrid retrieval. Merge the keyword ranking and the meaning ranking with
reciprocal rank fusion (RRF), but keep the MEANING cosine as the score for the refusal gate."""
import sys


def rrf(rankings, k=60):
    """rankings: a list of ranked id lists, best first. Returns [(id, rrf_score)], best first.
    Each list gives an item 1 / (k + rank). An item that several lists like adds up."""
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


class HybridRetriever:
    """Same interface as the other retrievers: search(q, k) -> [(chunk, score)].
    The ORDER comes from RRF. The SCORE is the meaning cosine of that chunk, because RRF
    numbers only describe ranks (they are always about 0.03) and cannot say 'this is off topic'."""

    def __init__(self, keyword, meaning, pool=10, k_rrf=60):
        self.keyword, self.meaning = keyword, meaning
        self.chunks = meaning.chunks
        self.pool, self.k_rrf = pool, k_rrf

    def _parts(self, q):
        kw = self.keyword.search(q, self.pool)
        mn_all = self.meaning.search(q, len(self.chunks))   # every chunk, so any chunk has a cosine
        by_id = {c.id: c for c, _ in kw}
        by_id.update({c.id: c for c, _ in mn_all})
        cosine = {c.id: s for c, s in mn_all}
        fused = rrf([[c.id for c, _ in kw], [c.id for c, _ in mn_all[: self.pool]]], self.k_rrf)
        return fused, by_id, cosine, kw, mn_all

    def search(self, q, k=5):
        fused, by_id, cosine, _kw, _mn = self._parts(q)
        return [(by_id[i], cosine[i]) for i, _score in fused[:k]]

    def explain(self, q, k=5):
        """For learning: show why each chunk is where it is."""
        fused, by_id, cosine, kw, mn_all = self._parts(q)
        kw_rank = {c.id: r for r, (c, _) in enumerate(kw, 1)}
        mn_rank = {c.id: r for r, (c, _) in enumerate(mn_all, 1)}
        print(f"\nQuestion: {q}\n")
        print(f"{'chunk':10s} {'section':34s} {'kw rank':>8s} {'meaning rank':>13s} {'rrf':>7s} {'cosine':>7s}")
        for i, score in fused[:k]:
            c = by_id[i]
            print(f"{i:10s} {c.heading[:33]:34s} {str(kw_rank.get(i, '-')):>8s} "
                  f"{str(mn_rank.get(i) if mn_rank.get(i, 99) <= self.pool else '-'):>13s} {score:7.4f} {cosine[i]:7.3f}")


if __name__ == "__main__":
    from rag import load_chunks, KeywordRetriever, MeaningRetriever
    chunks = load_chunks()
    h = HybridRetriever(KeywordRetriever(chunks), MeaningRetriever(chunks))
    h.explain(" ".join(sys.argv[1:]) or "how much does a replacement debit card cost")
