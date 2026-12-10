"""Step 2 — the index and BM25 retrieval.

BM25 is the exact-words retriever: it scores a passage by how often the
question's words appear in it, weighted by how rare those words are in
the whole corpus (IDF) and adjusted for passage length. It is very good
at exact terms — policy numbers, defined terms, figures — and blind to
meaning: a question phrased with different words than the document will
score low. That blindness is why Step 3 adds vector search and Step 4
fuses the two.

The index here is in-memory and built from the ingested passages. The
interface (build once, search many times) is the same one the Pinecone
backend will implement in a later phase.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from doclens.ingest import Passage

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Common English words carry no retrieval signal; left in, they let a
# long passage win on 'the' and 'what' alone. Removed on both sides —
# documents and questions — by the one tokenizer.
_STOPWORDS = frozenset(
    "a an the and or of to in is are was were be been for on with as at by "
    "from it its this that these those i you he she we they do does did "
    "have has had what when where who how many much can could will would "
    "shall should may might not no if then than so such".split()
)


def _stem(token: str) -> str:
    """A light suffix stemmer: 'reported', 'reporting' and 'report' must
    land on the same token, or exact-match BM25 misses the passage that
    answers the question. Deliberately simple — consistency between the
    document side and the question side is what matters."""
    if len(token) <= 3 or token.isdigit():
        return token
    for suffix in ("ingly", "edly", "ing", "ed"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            base = token[: -len(suffix)]
            if len(base) >= 2 and base[-1] == base[-2]:
                base = base[:-1]  # 'stopped' -> 'stop', not 'stopp'
            return base
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("es") and len(token) > 3:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens: stopwords removed, word endings
    stemmed. The same tokenizer is used for documents and questions, so
    '100,000' splits the same way on both sides ('100', '000') and
    'reported' meets 'report' in the middle."""
    return [
        _stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS
    ]


class BM25Index:
    """An Okapi BM25 index over a fixed list of passages."""

    def __init__(self, passages: list[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1 = k1
        self.b = b
        self._term_freqs: list[Counter[str]] = []
        self._doc_freq: Counter[str] = Counter()
        total_len = 0
        for passage in passages:
            tokens = tokenize(passage.text)
            freqs = Counter(tokens)
            self._term_freqs.append(freqs)
            total_len += len(tokens)
            for term in freqs:
                self._doc_freq[term] += 1
        self._avg_len = total_len / len(passages) if passages else 0.0

    def _idf(self, term: str) -> float:
        df = self._doc_freq.get(term, 0)
        n = len(self.passages)
        # Non-negative IDF variant (Lucene-style): rare terms weigh more.
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 5) -> list[tuple[Passage, float]]:
        """Return the top-k passages for a question, best score first.

        Passages scoring zero (no shared terms) are not returned — an
        empty result is information the caller must handle honestly.
        """
        query_terms = set(tokenize(query))
        if not query_terms or not self.passages:
            return []
        scored: list[tuple[Passage, float]] = []
        for passage, freqs in zip(self.passages, self._term_freqs):
            doc_len = sum(freqs.values())
            length_norm = 1.0 - self.b + self.b * (doc_len / self._avg_len if self._avg_len else 1.0)
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term, 0)
                if tf:
                    score += self._idf(term) * (tf * (self.k1 + 1.0)) / (tf + self.k1 * length_norm)
            if score > 0.0:
                scored.append((passage, score))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]
