# bank-rag-py

A small, measured retrieval system for bank policy questions, written in Python. It finds the passage that answers a question, or refuses when the documents do not cover it.

This is a Python port of my Kotlin project [bank-policy-rag](https://github.com/appie21/bank-policy-rag). The goal is not a demo: every number below comes from a script in this repo, with the uncertainty shown.

## What is in the repo
- `rag.py` chunks 5 policy documents (cards, fees, KYC, loans, UPI) into 30 chunks by heading, with 80-word windows and 15 words of overlap. It has two retrievers: BM25 keyword search and MiniLM meaning search (`all-MiniLM-L6-v2`, cosine similarity).
- `eval.py` measures hit@1 and hit@3 with a 95% Wilson interval, tunes a refusal threshold on a dev set only, then runs a held-out set once.
- `data/` holds the documents, 85 dev questions and 50 held-out questions (40 answerable, 10 out of scope).
- `tests/` has 4 unit tests for the chunker and the data loaders.

## Results (held-out: 40 answerable questions)
| Retriever | hit@1 | hit@3 |
|---|---|---|
| Keyword (BM25) | 28/40 (95% range 55-82%) | 31/40 (62-88%) |
| Meaning (MiniLM) | 38/40 (83-99%) | 39/40 (87-100%) |

With 40 questions a score is a range, not a point. At hit@1 the meaning retriever's range (83-99%) does not overlap the keyword one (55-82%). At hit@3 the two ranges touch, so that gap is less certain.

## Refusal threshold
If the best chunk scores below a threshold, the system refuses instead of answering. The threshold is chosen on the dev questions only, then the held-out questions are run once. Two scoring rules were tried:

| Rule used to pick the threshold on dev | Threshold | Correct | Wrongly refused | Out of scope refused |
|---|---|---|---|---|
| correct + refused out-of-scope - 3 x wrong | 0.40 | 35 of 40 | 5 | 4 of 10 |
| the same, minus 2 for each out-of-scope question still answered | 0.55 | 21 of 40 | 19 | 9 of 10 |

Neither is simply better. Refusing more off-topic questions costs many good answers, because the best-chunk score does not cleanly separate the two groups. The penalty weight is a business decision about how bad a wrong answer is, not a fact in the data.

## Run it (Windows PowerShell)
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m pytest -q                 # 4 passed
    python eval.py --no-meaning         # keyword only, works offline
    python eval.py                      # adds MiniLM; the first run downloads the model

## Known limits
- The corpus is small (30 chunks from 5 documents) and the questions are few, so results will not carry over to a real bank's documents.
- At a threshold of 0.40, 6 of the 10 held-out out-of-scope questions still got an answer, so a single score threshold is not enough on its own.
- There is no language model and no answer generation yet: the code finds passages, it does not write answers.

## Planned next
Hybrid retrieval with reciprocal rank fusion, a FastAPI `/ask` endpoint that returns a citation or a refusal, and vectors stored in Postgres with pgvector.

## License
MIT, see `LICENSE`.
