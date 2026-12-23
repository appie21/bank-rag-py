"""Day 2: compare keyword, meaning and hybrid on the held-out questions, then tune each gate on dev only.
  python eval_hybrid.py          in-memory vectors
  python eval_hybrid.py --pg     vectors read from Postgres (numbers should match)"""
import sys

from eval import outcome, report_hits, tune          # your Day 1 functions, unchanged
from hybrid import HybridRetriever
from rag import KeywordRetriever, MeaningRetriever, load_cases, load_chunks

if __name__ == "__main__":
    chunks = load_chunks()
    held, dev = load_cases("data/heldout.tsv"), load_cases("data/dev.tsv")
    kw = KeywordRetriever(chunks)
    if "--pg" in sys.argv:
        from store_pg import PgMeaningRetriever
        mn = PgMeaningRetriever(chunks)
    else:
        mn = MeaningRetriever(chunks)
    hy = HybridRetriever(kw, mn)

    print(f"{len(chunks)} chunks, held-out {len(held)}, dev {len(dev)}")
    for name, r in (("keyword", kw), ("meaning", mn), ("hybrid", hy)):
        report_hits(name, r, held)

    cands = [x / 100 for x in range(40, 90, 5)]
    for name, r in (("meaning", mn), ("hybrid", hy)):
        t, dev_o = tune(r, dev, cands)
        print(f"\n{name}: threshold chosen on DEV only: {t:.2f}   dev: {dev_o}")
        print(f"{name}: held-out at that threshold: {outcome(r, held, t)}")
