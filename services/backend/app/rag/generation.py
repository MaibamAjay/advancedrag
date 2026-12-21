"""Prompt building, the no-answer message, and mapping `[n]` markers to citations."""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.rag.retrieval import RetrievedChunk

NO_ANSWER = "I couldn't find information about this in your documents."

SNIPPET_CHARS = 300

INSTRUCTIONS = """You answer questions using only the numbered sources provided by the user.

Rules:
- Use only facts stated in the sources. Do not use outside knowledge.
- Cite every statement with the number of its source in square brackets, like [2].
  Cite several sources like [1][3]. Only cite numbers that appear in the sources.
- Combine facts from several sources when the answer needs them.
- If the sources answer only part of the question, answer that part and say
  briefly what the sources do not cover.
- If the question assumes something the sources contradict, say so and give
  what the sources state instead.
- Only if no source is relevant to the question at all, reply exactly:
  "I couldn't find information about this in your documents."
- Be concise and answer in the language of the question."""


def pages_label(page_from: int | None, page_to: int | None) -> str:
    if page_from is None:
        return ""
    if page_to is None or page_to == page_from:
        return f"page {page_from}"
    return f"pages {page_from}-{page_to}"


def format_source(number: int, chunk: RetrievedChunk) -> str:
    parts = [chunk.filename]
    if chunk.headings:
        parts.append(" > ".join(chunk.headings))
    if label := pages_label(chunk.page_from, chunk.page_to):
        parts.append(label)
    return f"[{number}] {' | '.join(parts)}\n{chunk.text}"


def build_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> tuple[str, str]:
    """(instructions, user prompt) with the chunks numbered [1]..[n]."""
    sources = "\n\n".join(format_source(i, chunk) for i, chunk in enumerate(chunks, start=1))
    return INSTRUCTIONS, f"Sources:\n\n{sources}\n\nQuestion: {question}"


_CITATION_GROUP = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def cited_numbers(answer: str, max_number: int) -> list[int]:
    """Source numbers cited in the answer, in order of first appearance, valid ones only.

    Accepts [2], [1][3] and [1, 3].
    """
    seen: list[int] = []
    for group in _CITATION_GROUP.findall(answer):
        for part in group.split(","):
            number = int(part)
            if 1 <= number <= max_number and number not in seen:
                seen.append(number)
    return seen


@dataclass(frozen=True)
class CitationData:
    number: int
    chunk: RetrievedChunk

    @property
    def snippet(self) -> str:
        text = " ".join(self.chunk.text.split())
        return text if len(text) <= SNIPPET_CHARS else text[: SNIPPET_CHARS - 1].rstrip() + "…"


def citations_for(answer: str, chunks: Sequence[RetrievedChunk]) -> list[CitationData]:
    """The sources the answer actually cites, keeping the numbers used in the answer."""
    return [CitationData(n, chunks[n - 1]) for n in cited_numbers(answer, len(chunks))]
