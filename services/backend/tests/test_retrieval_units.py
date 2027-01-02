"""Prompt building and citation mapping (no services needed)."""

import uuid

from app.rag.generation import (
    NO_ANSWER,
    build_prompt,
    citations_for,
    cited_numbers,
    pages_label,
)
from app.rag.retrieval import RetrievedChunk, to_chunk
from app.search.base import Hit


def chunk(n: int, **kw) -> RetrievedChunk:
    base = dict(
        chunk_id=f"doc:{n}",
        document_id=str(uuid.uuid4()),
        filename=f"file{n}.pdf",
        chunk_index=n,
        page_from=n,
        page_to=n + 1,
        headings=("Guide", f"Part {n}"),
        text=f"Text of chunk {n}.",
        score=1.0 / n,
    )
    return RetrievedChunk(**(base | kw))


def test_chunk_from_a_hit_with_missing_fields_and_float_numbers() -> None:
    """As Pinecone returns it: no nulls, and every number a float."""
    fields = {"document_id": "d", "filename": "a.pdf", "position": 3.0, "page_to": 2.0, "text": "t"}
    chunk = to_chunk(Hit("d:3", 0.03, fields))
    assert (chunk.chunk_index, chunk.page_from, chunk.page_to) == (3, None, 2)
    assert str(chunk.page_to) == "2" and chunk.headings == ()


def test_prompt_numbers_sources_with_filename_headings_and_pages() -> None:
    instructions, prompt = build_prompt("What?", [chunk(1), chunk(2, page_to=2, headings=())])
    assert "[2]" in instructions and "only" in instructions
    assert "[1] file1.pdf | Guide > Part 1 | pages 1-2\nText of chunk 1." in prompt
    assert "[2] file2.pdf | page 2\nText of chunk 2." in prompt
    assert prompt.endswith("Question: What?")


def test_cited_numbers_parsing() -> None:
    assert cited_numbers("A [2]. B [1][3]. C [2, 4]. D [9] [0] [x]", 4) == [2, 1, 3, 4]
    assert cited_numbers("no citations", 4) == []


def test_citations_follow_the_answer() -> None:
    chunks = [chunk(1), chunk(2), chunk(3)]
    cites = citations_for("Use [3] and [1]. Again [3].", chunks)
    assert [(c.number, c.chunk.filename) for c in cites] == [(3, "file3.pdf"), (1, "file1.pdf")]


def test_snippet_is_trimmed() -> None:
    (cite,) = citations_for("[1]", [chunk(1, text="word " * 200)])
    assert len(cite.snippet) <= 300 and cite.snippet.endswith("…")


def test_pages_label() -> None:
    assert pages_label(None, None) == ""
    assert pages_label(3, 3) == "page 3"
    assert pages_label(3, 5) == "pages 3-5"
    assert NO_ANSWER.startswith("I couldn't find")
