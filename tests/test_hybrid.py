from hybrid import HybridRetriever, rrf
from rag import Chunk


def test_rrf_formula():
    assert rrf([["x"]], k=60) == [("x", 1 / 61)]


def test_item_both_lists_like_beats_item_only_one_list_ranks_first():
    out = rrf([["a", "b"], ["b", "c"]])
    assert [i for i, _ in out][0] == "b"


class Fake:
    """A retriever with a fixed answer, so no model is needed."""
    def __init__(self, chunks, ranking, scores=None):
        self.chunks, self.ranking = chunks, ranking
        self.scores = scores or {c.id: 0.0 for c in chunks}

    def search(self, q, k=5):
        by = {c.id: c for c in self.chunks}
        return [(by[i], self.scores[i]) for i in self.ranking][:k]


def _chunks():
    return [Chunk(f"d#{i}", "d", f"h{i}", f"text {i}") for i in range(3)]


def test_hybrid_order_comes_from_rrf():
    cs = _chunks()
    kw = Fake(cs, ["d#0", "d#1", "d#2"])
    mn = Fake(cs, ["d#2", "d#0", "d#1"], {"d#2": 0.9, "d#0": 0.5, "d#1": 0.1})
    got = HybridRetriever(kw, mn).search("q", 3)
    assert [c.id for c, _ in got] == ["d#0", "d#2", "d#1"]     # meaning alone would put d#2 first


def test_hybrid_score_is_the_meaning_cosine_not_the_rrf_number():
    cs = _chunks()
    kw = Fake(cs, ["d#0", "d#1", "d#2"])
    mn = Fake(cs, ["d#2", "d#0", "d#1"], {"d#2": 0.9, "d#0": 0.5, "d#1": 0.1})
    (top, score), = HybridRetriever(kw, mn).search("q", 1)
    assert top.id == "d#0" and score == 0.5          # an RRF score would be about 0.03


def test_chunk_only_the_keyword_search_found_still_gets_a_cosine():
    cs = _chunks()
    kw = Fake(cs, ["d#2"])                            # keyword found only d#2
    mn = Fake(cs, ["d#0", "d#1", "d#2"], {"d#0": 0.9, "d#1": 0.8, "d#2": 0.3})
    got = dict((c.id, s) for c, s in HybridRetriever(kw, mn, pool=2).search("q", 3))
    assert got["d#2"] == 0.3
