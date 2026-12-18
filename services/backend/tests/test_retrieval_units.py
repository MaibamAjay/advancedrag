"""Hybrid query building, prompt building and citation mapping (no services needed)."""

import uuid

from app.rag.generation import (
    NO_ANSWER,
    build_prompt,
    citations_for,
    cited_numbers,
    pages_label,
)
from app.rag.retrieval import RetrievedChunk, build_hybrid_query, map_hits

OWNER = uuid.UUID("11111111-1111-1111-1111-111111111111")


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


def test_both_subqueries_carry_the_owner_filter() -> None:
    body = build_hybrid_query([0.1, 0.2], {"refund": 1.2}, OWNER, size=6, candidates=30)
    dense, sparse = body["query"]["hybrid"]["queries"]
    owner = {"term": {"owner_id": str(OWNER)}}
    assert dense["knn"]["dense_embedding"]["filter"] == owner
    assert dense["knn"]["dense_embedding"]["k"] == 30
    assert sparse["bool"]["filter"] == [owner]
    assert sparse["bool"]["must"][0]["neural_sparse"]["sparse_embedding"]["query_tokens"] == {
        "refund": 1.2
    }
    assert body["size"] == 6
    assert body["query"]["hybrid"]["pagination_depth"] == 30
    assert set(body["_source"]["excludes"]) >= {"dense_embedding", "sparse_embedding"}


def test_empty_sparse_tokens_match_nothing_but_keep_the_filter() -> None:
    body = build_hybrid_query([0.1], {}, OWNER, size=6, candidates=30)
    sparse = body["query"]["hybrid"]["queries"][1]
    assert sparse["bool"]["must"] == [{"match_none": {}}]
    assert sparse["bool"]["filter"] == [{"term": {"owner_id": str(OWNER)}}]


def test_document_scope_keeps_the_owner_filter() -> None:
    doc = uuid.uuid4()
    body = build_hybrid_query([0.1], {"refund": 1.0}, OWNER, size=6, candidates=30, document_id=doc)
    dense, sparse = body["query"]["hybrid"]["queries"]
    scoped = {
        "bool": {
            "filter": [
                {"term": {"owner_id": str(OWNER)}},
                {"term": {"document_id": str(doc)}},
            ]
        }
    }
    assert dense["knn"]["dense_embedding"]["filter"] == scoped
    assert sparse["bool"]["filter"] == [scoped]


def test_map_hits() -> None:
    response = {
        "hits": {
            "hits": [
                {
                    "_id": "d:0",
                    "_score": 0.03,
                    "_source": {
                        "document_id": "d",
                        "filename": "a.pdf",
                        "chunk_index": 0,
                        "page_from": None,
                        "page_to": None,
                        "headings": ["H"],
                        "text": "t",
                    },
                }
            ]
        }
    }
    (hit,) = map_hits(response)
    assert hit.chunk_id == "d:0" and hit.headings == ("H",) and hit.page_from is None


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
