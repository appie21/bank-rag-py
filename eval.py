"""Step 2: measure both retrievers on the held-out questions, then tune the refusal threshold on dev only."""
import math
import sys
from rag import load_chunks, load_cases, KeywordRetriever, norm


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - m) / d, (c + m) / d


def hit_at(retriever, cases, k):
    answerable = [c for c in cases if c[2]]
    hits = 0
    for _t, q, gold in answerable:
        top = retriever.search(q, 5)[:k]
        if any(norm(gold) in norm(ch.text) for ch, _s in top):
            hits += 1
    return hits, len(answerable)


def outcome(retriever, cases, threshold):
    """With a refusal gate: refuse when the best score is below the threshold."""
    correct = wrong = wrongly_refused = oos_refused = oos = 0
    for _t, q, gold in cases:
        (ch, score), = retriever.search(q, 1)
        refused = score < threshold
        if gold is None:
            oos += 1
            oos_refused += refused
        elif refused:
            wrongly_refused += 1
        elif norm(gold) in norm(ch.text):
            correct += 1
        else:
            wrong += 1
    return dict(correct=correct, wrong=wrong, wrongly_refused=wrongly_refused, oos_refused=oos_refused, oos=oos)


def report_hits(name, retriever, cases):
    for k in (1, 3):
        h, n = hit_at(retriever, cases, k)
        lo, hi = wilson(h, n)
        print(f"{name:8s} hit@{k}: {h}/{n}   95% range {lo:.0%}-{hi:.0%}")


def tune(retriever, dev_cases, candidates):
    best = None
    for t in candidates:
        o = outcome(retriever, dev_cases, t)
        score = o["correct"] + o["oos_refused"] - 3 * o["wrong"] - 2 * (o["oos"] - o["oos_refused"])    # a wrong answer costs more than a refusal
        if best is None or score > best[0]:
            best = (score, t, o)
    return best[1], best[2]


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"{len(chunks)} chunks")
    held = load_cases("data/heldout.tsv")
    dev = load_cases("data/dev.tsv")
    print(f"held-out: {len(held)} questions, dev: {len(dev)} questions")

    kw = KeywordRetriever(chunks)
    report_hits("keyword", kw, held)

    if "--no-meaning" in sys.argv:
        sys.exit(0)
    from rag import MeaningRetriever
    mn = MeaningRetriever(chunks)
    report_hits("minilm", mn, held)

    cands = [x / 100 for x in range(40, 90, 5)]
    t, dev_o = tune(mn, dev, cands)
    print(f"\nthreshold chosen on DEV only: {t:.2f}  dev result: {dev_o}")
    print("held-out result at that threshold (run once, do not tune on it):")
    print(outcome(mn, held, t))
