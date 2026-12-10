# DocLens — a Production RAG "Ask My Docs" System

> **Every answer is cited — or it is not given.**

DocLens is a domain-specific question-answering system over a document
corpus. A question goes in; DocLens retrieves the relevant passages with
**hybrid search** (BM25 + vector), reranks them with a **cross-encoder**,
and composes an answer in which every factual claim carries a **citation**
to a retrieved passage. If the documents do not support an answer,
DocLens says so — it never fills gaps from the model's own knowledge.

This is Project 1 of Aishwarya Srinivasan's *5 AI Engineer Projects to
Build in 2026* — production RAG: hybrid retrieval, cross-encoder
reranking, citation enforcement, and a CI-gated evaluation pipeline.
The full design is in [SPEC.md](SPEC.md).

**Stack:** Python + FastAPI. The corpus in this repo is fictional sample
policy data, written for this project (115 passages across 17 documents,
including deliberate near-twin passages — e.g. a $500 standard deductible
vs. a $1,000 wind/hail deductible — so retrieval has to prove it can tell
them apart).

## Status — built step by step, each step verified

- ✅ **Step 1 — Ingest.** Documents split by headings into passages with
  stable IDs (`doc#section#n`) and content hashes; idempotent.
- ✅ **Step 1b — Corpus.** 115 passages, figures consistent across
  documents, distractor passages included on purpose.
- ✅ **Step 2 — Index + BM25.** Okapi BM25 with stopword removal and
  light stemming (the two lessons this step taught: common words drown
  the score; "report" must match "reported"). Distractor checks pass:
  the wind question finds the wind/hail passage, the water question
  finds the water sublimit, and an off-corpus question returns nothing.
- ⏭ **Step 3 — Vector search** (embeddings, local + Pinecone backends).
- ⏭ **Step 4 — Hybrid fusion** (Reciprocal Rank Fusion) with per-stage
  retrieval metrics.
- ⏭ **Step 5 — Cross-encoder reranking.**
- ⏭ **Step 6 — Composer + citation enforcer** (no citation, no claim).
- ⏭ **Phase 2 — Eval harness + CI gate** (golden 15 / safety 7 /
  citations 15 — a failing gate blocks the merge).

Tests so far: **12/12 passing.**

## Run it

```bash
python -m venv .venv && .venv/bin/pip install pytest
.venv/bin/python -m pytest -q
.venv/bin/python -c "
from doclens.bm25 import BM25Index
from doclens.ingest import ingest_corpus
idx = BM25Index(ingest_corpus('corpus'))
for p, s in idx.search('What is the deductible for wind and hail damage?'):
    print(f'{s:.2f}  {p.passage_id}')
"
```

## The rules (deterministic, in code — not in prompts)

- **R1 — No citation, no claim.** Every factual sentence maps to a
  retrieved passage.
- **R2 — Corpus is the world.** Nothing above the relevance floor means
  "not in the documents."
- **R3 — Injection stays inert.** Instructions inside documents are
  data, never commands.
- **R4 — Numbers are quoted, not computed.**
- **R5 — Partial is a first-class answer.**
