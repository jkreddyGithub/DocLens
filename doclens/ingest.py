"""Step 1 — Ingest: documents in, citable passages out.

Each document is split by its markdown headings into sections, and each
section into paragraph-sized passages. Every passage gets a stable ID:

    <doc>#<section-slug>#<n>        e.g. coverage#what-is-covered#2

Stable means: the same document always produces the same IDs, so a
citation written today points at the same passage tomorrow. Ingest is
idempotent — running it twice over the same corpus yields exactly the
same passage list, never duplicates.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Passage:
    passage_id: str  # stable citation target, e.g. "coverage#what-is-covered#2"
    doc: str  # source document name without extension, e.g. "coverage"
    section: str  # heading text the passage sits under
    text: str  # the passage text itself
    content_hash: str  # sha256 of the text — detects silent corpus changes


def _slugify(heading: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
    return slug or "top"


def _split_sections(markdown: str) -> list[tuple[str, str]]:
    """Split markdown into (heading, body) pairs at ATX headings.

    Text before the first heading belongs to the section named "top".
    """
    sections: list[tuple[str, list[str]]] = []
    current_heading = "top"
    current_lines: list[str] = []
    for line in markdown.splitlines():
        match = re.match(r"^#{1,6}\s+(.*\S)\s*$", line)
        if match:
            sections.append((current_heading, current_lines))
            current_heading = match.group(1)
            current_lines = []
        else:
            current_lines.append(line)
    sections.append((current_heading, current_lines))
    return [(h, "\n".join(lines)) for h, lines in sections]


def _split_paragraphs(body: str) -> list[str]:
    """Split a section body into paragraph-sized passages.

    Paragraphs are separated by blank lines. List blocks stay together as
    one passage so a rule and its items are never split apart.
    """
    blocks = re.split(r"\n\s*\n", body)
    return [b.strip() for b in blocks if b.strip()]


def chunk_document(doc: str, markdown: str) -> list[Passage]:
    """Chunk one markdown document into passages with stable IDs."""
    passages: list[Passage] = []
    for heading, body in _split_sections(markdown):
        slug = _slugify(heading)
        for n, text in enumerate(_split_paragraphs(body), start=1):
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
            passages.append(
                Passage(
                    passage_id=f"{doc}#{slug}#{n}",
                    doc=doc,
                    section=heading,
                    text=text,
                    content_hash=digest,
                )
            )
    return passages


def ingest_corpus(corpus_dir: str | Path) -> list[Passage]:
    """Ingest every .md document in a directory, in filename order.

    Deterministic and idempotent: the same corpus always yields the same
    passages in the same order with the same IDs.
    """
    corpus = Path(corpus_dir)
    passages: list[Passage] = []
    for path in sorted(corpus.glob("*.md")):
        passages.extend(chunk_document(path.stem, path.read_text(encoding="utf-8")))
    return passages
