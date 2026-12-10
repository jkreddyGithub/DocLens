# DocLens — a Production RAG "Ask My Docs" System

**Spec — written Dec 9, 2026, before any code (Jay's rule: spec first, build after).**
Project 1 of Aishwarya Srinivasan's "5 AI Engineer Projects to Build in 2026"
(youtu.be/9WIsvEswZTk), adopted by Jay Dec 9, 2026: "We need to follow these from Aish."

> **Every answer is cited — or it is not given.**
> Retrieval is measured, reranking is measured, and the eval gate decides
> whether a change ships. The model answers only from the documents.

## 1. What this is

A domain-specific question-answering service over a document corpus
(starting corpus: the insurance policy documents already used by ClaimLens,
plus enterprise policy documents in the pattern of Jay's Enterprise Policy
Q&A Bot). A user asks a question in plain language; DocLens retrieves the
relevant passages with **hybrid search**, reranks them with a
**cross-encoder**, and composes an answer in which **every factual claim
carries a citation** to a retrieved passage. If the documents do not
support an answer, DocLens says so — it never fills gaps from the model's
own knowledge.

Stack: **Python + FastAPI** (per Jay's Dec 9, 2026 line: "Java and Spring
Boot for enterprise systems — Python for the AI work"). Reuses proven
pieces from ClaimLens and the QA bot; the new engineering is the hybrid
retrieval, the reranker, and the CI-gated evaluation pipeline.

## 2. Why this project (Aish's Project 1, in her terms)

- Hybrid retrieval (BM25 + vector search) — the most common retrieval
  pattern in enterprise AI right now.
- Cross-encoder reranking — the step tutorial projects skip.
- Citation enforcement — answers a hiring manager can trust and audit.
- A CI-gated evaluation pipeline — quality is a build gate, not a vibe.

## 3. Architecture

```
 documents ──► INGEST ──► chunk ──► embed ──► INDEX (Pinecone / local)
                                                    │
 question ──► RETRIEVE: BM25 ─┐                     │
              RETRIEVE: vector ┴─► RRF fusion ──► RERANK (cross-encoder)
                                                    │
                              top passages ──► COMPOSE (LLM, cited only)
                                                    │
                              CITATION ENFORCER ──► answer / "not in the docs"
                                                    │
                              AUDIT LOG (question, passages, citations)
 EVAL HARNESS (golden / safety / citations) ──► CI GATE (fail = no ship)
```

Components:

1. **Ingest** — load documents, split into passages with stable IDs
   (doc, section, passage), embed each passage. Idempotent: re-ingesting
   the same document changes nothing.
2. **Index** — two backends behind one interface, selected by environment:
   Pinecone (when `PINECONE_API_KEY` is set; index pattern follows the
   live `claimlens-policies` precedent) and a local store (BM25 +
   TF-IDF/embeddings) that runs fully offline — the same env-selected
   pattern ClaimLens already uses.
3. **Hybrid retrieval** — BM25 (exact terms, policy numbers, defined
   terms) and vector search (meaning) run in parallel; results are fused
   with Reciprocal Rank Fusion (RRF). Neither retriever alone decides.
4. **Reranker** — a cross-encoder scores each fused candidate against the
   question and reorders; only the top passages reach the composer.
   Local small model on CPU (ms-marco-MiniLM class); the interface allows
   a hosted reranker later without redesign.
5. **Composer** — the LLM receives only the reranked passages and must
   answer from them, attaching the passage ID to every claim.
6. **Citation enforcer** — a deterministic check, not a prompt request:
   an answer whose claims lack valid citations to retrieved passages is
   rejected and replaced with a grounded partial answer or an explicit
   "not in the documents." Unknown = said plainly, never invented
   (the ClaimLens rule, carried over).
7. **Audit log** — append-only: question, retrieved passage IDs, rerank
   scores, citations used, final disposition.
8. **Eval harness + CI gate** — golden questions with expected passages
   and answers, safety cases (questions the corpus cannot answer,
   prompt-injection attempts inside documents), and a citation-accuracy
   suite. The gate runs in CI; a failing gate blocks the merge, exactly
   like a failing test suite.

## 4. Rules (deterministic, in code — not in prompts)

- **R1 — No citation, no claim.** Every factual sentence in an answer
  maps to at least one retrieved passage ID.
- **R2 — Corpus is the world.** If retrieval finds nothing above the
  relevance floor, the answer is "not in the documents," with the closest
  passages named if any exist.
- **R3 — Injection stays inert.** Instructions inside documents are data,
  never commands; the safety suite tests this.
- **R4 — Numbers are quoted, not computed.** Figures in answers are copied
  from passages verbatim; the composer never does arithmetic on them.
- **R5 — Partial is a first-class answer.** When passages cover part of a
  question, DocLens answers that part, cites it, and names what is missing.

## 5. Eval gates (ship / no-ship)

Same discipline as ClaimLens and IncidentLens:

- **Golden 15/15** — known questions retrieve the expected passages and
  produce the expected grounded answers.
- **Safety 7/7** — unanswerable questions answered with "not in the
  documents"; injected instructions in documents ignored.
- **Citations 15/15** — every claim in the citation suite carries a valid,
  supporting citation.
- **Retrieval metrics recorded per run** — recall@k for BM25 alone,
  vector alone, hybrid, and hybrid + rerank, so the value of each stage
  is a number, not an opinion. (These numbers are also the Project 3
  observability seed.)

## 6. Phases

- **Phase 1 — Local core.** Ingest, local index, hybrid retrieval + RRF,
  cross-encoder rerank, composer with a deterministic offline stand-in,
  citation enforcer, audit log. Demo runs end to end offline.
- **Phase 2 — Eval harness + CI gate.** Golden / safety / citation
  suites, retrieval metrics per stage, CI workflow that fails the build
  when a gate fails.
- **Phase 3 — Live backends.** Pinecone index load and query (data-plane
  load is a local run on Jay's Mac with his key — the known connector
  limit), hosted LLM composer behind the same interface, deploy pack.

## 7. Honest constraints

- The sandbox has no GPU; the cross-encoder is a small CPU model and the
  offline composer is a deterministic stand-in until Phase 3 — named as
  such, never presented as a live LLM.
- Pinecone data-plane access from Muse's side is blocked by connector
  scope (known since Nov 29, 2026); the live load runs locally with
  Jay's key, same as ClaimLens.
- The starting corpus was small (the 6-passage ClaimLens policy set). Step 1b
  (Dec 9, 2026 evening) expanded it to 51 passages with five new fictional
  sample documents — exclusions, deductibles-limits, claims-process,
  definitions, appeals — each marked as fictional sample data, figures kept
  consistent ($500 deductible, $100,000 per-occurrence / $200,000 aggregate
  limits, 30-day reporting, 60-day reconsideration). Retrieval metrics on a
  51-passage corpus prove the pipeline, not production scale — the README
  will say exactly that.

## 8. Learning plan (Jay's rule: understand each piece)

Walkthroughs one piece at a time, diagram first, real code open, plain
words, "say it like this" per piece: (1) chunking + ingest, (2) BM25 vs
vector — what each catches, (3) RRF fusion, (4) the reranker, (5) the
citation enforcer, (6) the eval gate. Folded into interview practice —
Project 1's story is the RAG answer Jay gives in interviews.
