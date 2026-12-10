from pathlib import Path

from doclens.ingest import chunk_document, ingest_corpus

CORPUS = Path(__file__).resolve().parent.parent / "corpus"

SAMPLE = """# Coverage Guide

Intro paragraph before any section heading.

## What Is Covered

First covered item paragraph.

Second covered item paragraph.

## What Is Not Covered

- Exclusion one
- Exclusion two
"""


def test_sections_and_paragraphs_become_passages():
    passages = chunk_document("coverage", SAMPLE)
    texts = [p.text for p in passages]
    assert "Intro paragraph before any section heading." in texts
    assert "First covered item paragraph." in texts
    assert "Second covered item paragraph." in texts
    # the list block stays together as one passage
    assert any("Exclusion one" in t and "Exclusion two" in t for t in texts)


def test_passage_ids_are_stable_and_shaped():
    passages = chunk_document("coverage", SAMPLE)
    ids = [p.passage_id for p in passages]
    assert ids == [p.passage_id for p in chunk_document("coverage", SAMPLE)]
    assert "coverage#what-is-covered#1" in ids
    assert len(ids) == len(set(ids))  # no duplicates


def test_every_passage_knows_its_home():
    for p in chunk_document("coverage", SAMPLE):
        assert p.doc == "coverage"
        assert p.section
        assert p.text.strip()
        assert len(p.content_hash) == 12


def test_real_corpus_ingests_and_is_idempotent():
    first = ingest_corpus(CORPUS)
    second = ingest_corpus(CORPUS)
    assert len(first) > 0
    assert [p.passage_id for p in first] == [p.passage_id for p in second]
    docs = {p.doc for p in first}
    assert docs == {
        "amounts",
        "coverage",
        "fasttrack",
        "fraud",
        "injury",
        "timeliness",
        "appeals",
        "billing",
        "cancellation",
        "claims-process",
        "declarations",
        "deductibles-limits",
        "definitions",
        "endorsements",
        "exclusions",
        "privacy",
        "subrogation",
    }


def test_sample_corpus_is_big_enough_to_retrieve_over():
    """Step 1b+: the 6-passage ClaimLens set proved nothing; 100+ passages,
    including near-twin distractor passages, let retrieval prove itself."""
    passages = ingest_corpus(CORPUS)
    assert 100 <= len(passages) <= 130, f"expected 100-130 passages, got {len(passages)}"
    assert len({p.passage_id for p in passages}) == len(passages)  # no duplicates
    # every new sample doc is marked fictional sample data, in its own words
    for doc in ("appeals", "claims-process", "deductibles-limits", "definitions", "exclusions"):
        assert any(
            p.doc == doc and "fictional sample data" in p.text for p in passages
        ), f"{doc} is missing its sample-data marking"
