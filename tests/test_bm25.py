from pathlib import Path

import pytest

from doclens.bm25 import BM25Index, tokenize
from doclens.ingest import ingest_corpus

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


@pytest.fixture(scope="module")
def index() -> BM25Index:
    return BM25Index(ingest_corpus(CORPUS))


def test_tokenizer_splits_figures_the_same_on_both_sides():
    # 'the' is a stopword and drops out; figures split identically
    assert tokenize("The $100,000 limit") == ["100", "000", "limit"]


def test_tokenizer_stems_word_endings():
    assert tokenize("reported") == tokenize("report") == tokenize("reporting")


def test_wind_question_finds_the_wind_deductible_not_the_standard_one(index):
    results = index.search("What is the deductible for wind and hail damage?", k=3)
    assert results, "expected at least one hit"
    top_passage, _ = results[0]
    assert top_passage.doc == "endorsements"
    assert "1,000" in top_passage.text
    # the standard $500 deductible passage must not outrank the scoped one
    standard = [p for p, _ in results if "500" in p.text and p.doc != "endorsements"]
    assert not standard or results.index((standard[0], dict(results)[standard[0]])) > 0


def test_water_question_finds_the_water_sublimit(index):
    results = index.search("What is the limit for water damage?", k=3)
    top_passage, _ = results[0]
    assert top_passage.doc == "endorsements"
    assert "10,000" in top_passage.text


def test_reporting_window_question_finds_timeliness(index):
    results = index.search("How many days do I have to report a claim?", k=3)
    top_passage, _ = results[0]
    assert top_passage.doc in {"timeliness", "claims-process", "coverage"}
    assert "30" in top_passage.text


def test_unanswerable_question_returns_nothing(index):
    assert index.search("What is the capital of France?", k=5) == []


def test_scores_are_positive_and_sorted(index):
    results = index.search("deductible", k=5)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)
