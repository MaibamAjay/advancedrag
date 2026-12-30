"""Chunking (worker only: imports docling-core).

1. `structural_chunks(doc)`: Docling's HierarchicalChunker, which emits one item
   (paragraph, list or table) at a time with its heading path. Consecutive
   paragraphs under the same heading path are joined, so a chunk is the
   paragraphs of one section, a whole list, or a whole table (as Markdown). A
   chunk never crosses a section boundary. The text inside a picture (a PDF
   chart's title and labels) follows its caption, as a paragraph.
2. `split_to_fit(chunk, max_tokens, tokenizer)`: if the embedded text (headings
   + text, special tokens included) is over `max_tokens`, split the text
   recursively: paragraphs -> lines -> sentences -> words -> tokens, going
   deeper only for parts that still do not fit. Adjacent parts are packed into
   pieces up to the budget. Tables are split by rows, repeating the header row.
   Every piece keeps its parent's headings and page range.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument, PictureItem

# Below this many tokens left for the text (or a quarter of max_tokens, if smaller),
# the outermost headings are dropped.
MIN_TEXT_BUDGET = 32


@dataclass(frozen=True)
class Chunk:
    text: str
    headings: tuple[str, ...] = ()
    page_from: int | None = None
    page_to: int | None = None
    is_table: bool = False


def heading_prefix(headings: tuple[str, ...]) -> str:
    return "\n".join(headings)


def context_text(chunk: Chunk) -> str:
    """What gets embedded: the heading path, a blank line, then the text."""
    if not chunk.headings:
        return chunk.text
    return f"{heading_prefix(chunk.headings)}\n\n{chunk.text}"


class TokenCounter(Protocol):
    """Counts tokens the way the embedding model does.

    Counts must be additive over whitespace (count("a\\nb") == count("a") + count("b")),
    which holds for BERT-style WordPiece tokenizers such as BGE's.
    """

    special_tokens: int

    def count(self, text: str) -> int:
        """Tokens in `text`, without special tokens."""
        ...

    def split_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        """Cut `text` into pieces of at most `max_tokens` tokens each."""
        ...

    def tail(self, text: str, n: int) -> str:
        """The last `n` tokens of `text`, as text."""
        ...


class HfTokenCounter:
    """Token counting with a Hugging Face tokenizer (the dense model's)."""

    def __init__(self, tokenizer: object) -> None:
        self.tokenizer = tokenizer
        # Silence "sequence longer than max length" warnings: we only count here.
        tokenizer.model_max_length = 10**9  # type: ignore[attr-defined]
        # [CLS] and [SEP] for BERT-style tokenizers.
        self.special_tokens = len(tokenizer.encode("", add_special_tokens=True))  # type: ignore[attr-defined]

    @classmethod
    def from_pretrained(cls, model_name: str) -> "HfTokenCounter":
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(model_name))

    def _ids(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))  # type: ignore[attr-defined]

    def _decode(self, ids: list[int]) -> str:
        return str(self.tokenizer.decode(ids)).strip()  # type: ignore[attr-defined]

    def count(self, text: str) -> int:
        return len(self._ids(text))

    def split_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        ids = self._ids(text)
        pieces: list[str] = []
        start = 0
        while start < len(ids):
            size = max_tokens
            piece = self._decode(ids[start : start + size])
            # Decoding a slice can re-tokenize longer (e.g. a leading "##" piece): shrink.
            while size > 1 and self.count(piece) > max_tokens:
                size = max(1, size * 9 // 10)
                piece = self._decode(ids[start : start + size])
            if piece:
                pieces.append(piece)
            start += size
        return pieces

    def tail(self, text: str, n: int) -> str:
        return self._decode(self._ids(text)[-n:]) if n > 0 else ""


class ApproxTokenCounter:
    """Model-free counter for tests and fake mode.

    Each word counts ceil(len/4) tokens and each punctuation mark one token,
    roughly like WordPiece, and additive over whitespace.
    """

    special_tokens = 2
    _TOKEN = re.compile(r"\w+|[^\w\s]")

    def _pieces(self, text: str) -> list[str]:
        out: list[str] = []
        for match in self._TOKEN.findall(text):
            if match[0].isalnum() or match[0] == "_":
                out.extend(match[i : i + 4] for i in range(0, len(match), 4))
            else:
                out.append(match)
        return out

    def count(self, text: str) -> int:
        return sum(
            math.ceil(len(m) / 4) if (m[0].isalnum() or m[0] == "_") else 1
            for m in self._TOKEN.findall(text)
        )

    def split_by_tokens(self, text: str, max_tokens: int) -> list[str]:
        pieces = self._pieces(text)
        return ["".join(pieces[i : i + max_tokens]) for i in range(0, len(pieces), max_tokens)]

    def tail(self, text: str, n: int) -> str:
        return "".join(self._pieces(text)[-n:]) if n > 0 else ""


# --- structural chunks (Docling) ----------------------------------------------------


def _picture_text(picture: "PictureItem", doc: "DoclingDocument") -> str:
    """The text Docling found inside a picture, one item per line, without its captions and
    footnotes (Docling's serializer adds those)."""
    from docling_core.types.doc import TextItem

    skip = {ref.cref for ref in (*picture.captions, *picture.footnotes)}
    return "\n".join(
        item.text.strip()
        for item, _ in doc.iterate_items(root=picture, traverse_pictures=True)
        if isinstance(item, TextItem)
        and item.text.strip()
        and item.self_ref not in skip
        and (item.parent is None or item.parent.cref not in skip)
    )


def _serializer_provider() -> object:
    """Docling's chunking serializer, but with tables as Markdown (default is triplets) and
    with the text inside pictures (default is the caption only).

    Not `traverse_pictures=True`: a title inside a chart would become the heading of all the
    text after the chart.
    """
    from docling_core.transforms.chunker.hierarchical_chunker import (
        ChunkingDocSerializer,
        ChunkingSerializerProvider,
    )
    from docling_core.transforms.serializer.base import SerializationResult
    from docling_core.transforms.serializer.common import create_ser_result
    from docling_core.transforms.serializer.markdown import (
        MarkdownPictureSerializer,
        MarkdownTableSerializer,
    )

    class PictureTextSerializer(MarkdownPictureSerializer):
        def serialize(
            self, *, item: "PictureItem", doc: "DoclingDocument", **kwargs: Any
        ) -> SerializationResult:
            result = super().serialize(item=item, doc=doc, **kwargs)
            text = _picture_text(item, doc)
            if not text:
                return result
            inside = create_ser_result(text=text, span_source=item)
            parts = [result, inside] if result.text else [inside]
            return create_ser_result(text="\n\n".join(p.text for p in parts), span_source=parts)

    class ChunkSerializerProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: "DoclingDocument") -> ChunkingDocSerializer:
            return ChunkingDocSerializer(
                doc=doc,
                table_serializer=MarkdownTableSerializer(),
                picture_serializer=PictureTextSerializer(),
            )

    return ChunkSerializerProvider()


def structural_chunks(doc: "DoclingDocument") -> list[Chunk]:
    from docling_core.transforms.chunker.hierarchical_chunker import HierarchicalChunker
    from docling_core.types.doc import DocItemLabel

    chunker = HierarchicalChunker(serializer_provider=_serializer_provider())
    chunks: list[Chunk] = []
    # Paragraphs of the current section, waiting to be joined: (text, pages).
    pending: list[tuple[str, list[int]]] = []
    pending_headings: tuple[str, ...] = ()

    def flush() -> None:
        if pending:
            pages = [p for _, item_pages in pending for p in item_pages]
            chunks.append(_chunk("\n\n".join(t for t, _ in pending), pending_headings, pages))
            pending.clear()

    for raw in chunker.chunk(doc):
        text = raw.text.strip()
        if not text:
            continue
        meta = raw.meta  # DocMeta
        items = list(getattr(meta, "doc_items", None) or [])
        pages = [prov.page_no for item in items for prov in (getattr(item, "prov", None) or [])]
        headings = tuple(h.strip() for h in (getattr(meta, "headings", None) or []) if h)
        labels = {item.label for item in items}

        if labels and labels <= {DocItemLabel.TABLE}:
            flush()
            chunks.append(_chunk(compact_markdown_table(text), headings, pages, is_table=True))
        elif DocItemLabel.LIST_ITEM in labels:
            flush()
            chunks.append(_chunk(text, headings, pages))
        else:
            if pending and headings != pending_headings:
                flush()
            pending_headings = headings
            pending.append((text, pages))
    flush()
    return chunks


_CELL_SPLIT = re.compile(r"(?<!\\)\|")
_SEPARATOR_CELL = re.compile(r"^:?-{3,}:?$")


def compact_markdown_table(text: str) -> str:
    """Trim cell padding and shorten separator rows to `---`.

    Docling pads columns to equal width; every `-` and padded cell costs tokens,
    and the header + separator repeat in every piece of a split table.
    """
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not (stripped.startswith("|") and stripped.endswith("|")):
            lines.append(line)
            continue
        cells = [cell.strip() for cell in _CELL_SPLIT.split(stripped[1:-1])]
        if cells and all(_SEPARATOR_CELL.match(cell) for cell in cells):
            cells = ["---"] * len(cells)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _chunk(text: str, headings: tuple[str, ...], pages: list[int], is_table: bool = False) -> Chunk:
    return Chunk(
        text=text,
        headings=headings,
        page_from=min(pages) if pages else None,
        page_to=max(pages) if pages else None,
        is_table=is_table,
    )


# --- recursive splitting ------------------------------------------------------------

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH = re.compile(r"\n\s*\n")

# (splitter, joiner) per level: paragraphs, lines, sentences, words.
_LEVELS: list[tuple[Callable[[str], list[str]], str]] = [
    (_PARAGRAPH.split, "\n\n"),
    (lambda t: t.split("\n"), "\n"),
    (_SENTENCE_END.split, " "),
    (str.split, " "),
]
_WORD_LEVEL = 3


def _split_text(text: str, budget: int, tok: TokenCounter, level: int = 0) -> list[str]:
    if tok.count(text) <= budget:
        return [text]
    if level >= len(_LEVELS):
        return tok.split_by_tokens(text, budget)

    splitter, joiner = _LEVELS[level]
    parts = [p.strip() for p in splitter(text) if p.strip()]
    if len(parts) <= 1:
        return _split_text(text, budget, tok, level + 1)

    pieces: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for part in parts:
        part_tokens = tok.count(part)
        if part_tokens > budget:
            if current:
                pieces.append(joiner.join(current))
                current, current_tokens = [], 0
            pieces.extend(_split_text(part, budget, tok, level + 1))
            continue
        if current and current_tokens + part_tokens > budget:
            pieces.append(joiner.join(current))
            current, current_tokens = [], 0
        current.append(part)
        current_tokens += part_tokens
    if current:
        pieces.append(joiner.join(current))
    return pieces


_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?\s*$")


def _split_table(text: str, budget: int, tok: TokenCounter) -> list[str]:
    lines = [line for line in text.split("\n") if line.strip()]
    if len(lines) < 3 or not _TABLE_SEPARATOR.match(lines[1]):
        return _split_text(text, budget, tok)
    header = "\n".join(lines[:2])
    row_budget = budget - tok.count(header)
    if row_budget < budget // 2:  # header too large to repeat in every piece
        return _split_text(text, budget, tok)

    pieces: list[str] = []
    rows: list[str] = []
    rows_tokens = 0
    for row in lines[2:]:
        row_tokens = tok.count(row)
        if row_tokens > row_budget:
            if rows:
                pieces.append("\n".join([header, *rows]))
                rows, rows_tokens = [], 0
            pieces.extend(
                f"{header}\n{part}" for part in _split_text(row, row_budget, tok, _WORD_LEVEL)
            )
            continue
        if rows and rows_tokens + row_tokens > row_budget:
            pieces.append("\n".join([header, *rows]))
            rows, rows_tokens = [], 0
        rows.append(row)
        rows_tokens += row_tokens
    if rows:
        pieces.append("\n".join([header, *rows]))
    return pieces


def _text_budget(headings: tuple[str, ...], max_tokens: int, tok: TokenCounter) -> int:
    return (
        max_tokens - tok.special_tokens - (tok.count(heading_prefix(headings)) if headings else 0)
    )


def split_to_fit(
    chunk: Chunk, max_tokens: int, tokenizer: TokenCounter, overlap_tokens: int = 0
) -> list[Chunk]:
    """Split `chunk` so each piece's context_text fits in `max_tokens` (specials included)."""
    headings = chunk.headings
    budget = _text_budget(headings, max_tokens, tokenizer)
    min_text = max(1, min(MIN_TEXT_BUDGET, max_tokens // 4))
    while headings and budget < min_text:  # very long heading path: drop outer levels
        headings = headings[1:]
        budget = _text_budget(headings, max_tokens, tokenizer)
    if budget < 1:
        raise ValueError(f"max_tokens={max_tokens} leaves no room for text")
    chunk = replace(chunk, headings=headings)

    if tokenizer.count(chunk.text) <= budget:
        return [chunk]

    if chunk.is_table:  # rows repeat the header instead of overlapping
        pieces = _split_table(chunk.text, budget, tokenizer)
        return [replace(chunk, text=piece) for piece in pieces]

    overlap = min(overlap_tokens, budget // 2)
    pieces = _split_text(chunk.text, budget - overlap, tokenizer)
    if overlap:
        pieces = [pieces[0]] + [
            f"{tokenizer.tail(prev, overlap)} {cur}" for prev, cur in pairwise(pieces)
        ]
    return [replace(chunk, text=piece) for piece in pieces]
