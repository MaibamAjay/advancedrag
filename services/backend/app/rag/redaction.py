"""Removes secrets and critical personal data from a parsed document (worker only).

Runs on the whole Docling document, before chunking, so nothing found here reaches the index,
the embeddings or a language model. Secrets (Betterleaks) become `<SECRET>`; card, bank account
and government ID numbers (Presidio) become `<CREDIT_CARD>`, `<US_SSN>` and so on. Names, email
addresses and phone numbers stay, so they can be asked about. The stored file is not changed.
"""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.guardrails.pii import PiiGuard
from app.guardrails.secrets import SecretGuard

if TYPE_CHECKING:
    from docling_core.types.doc import DoclingDocument, TableItem

SECRET = "SECRET"  # noqa: S105


@dataclass(eq=False)
class _Slot:
    """One editable text of the document: a paragraph, a table cell, a link address."""

    text: str
    write: Callable[[str], None]


class _Text:
    """The whole document as one string that remembers which slot each part came from.

    A slot can appear more than once: table cells are repeated after their column's header.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._length = 0
        self._segments: list[tuple[int, _Slot]] = []  # (start, slot), in order

    def add(self, item: _Slot | str) -> None:
        text = item if isinstance(item, str) else item.text
        if not isinstance(item, str) and text:
            self._segments.append((self._length, item))
        self._parts.append(text)
        self._length += len(text)

    def __str__(self) -> str:
        return "".join(self._parts)

    def cuts(self, spans: list[tuple[int, int, str]]) -> dict[_Slot, list[tuple[int, int, str]]]:
        """Spans of the whole text as spans of its slots. In a span over several slots only the
        first gets the label; the others just lose their part."""
        cuts: dict[_Slot, list[tuple[int, int, str]]] = defaultdict(list)
        first = 0
        for start, end, label in sorted(spans):
            while first < len(self._segments):
                at, slot = self._segments[first]
                if at + len(slot.text) > start:
                    break
                first += 1
            for at, slot in self._segments[first:]:
                if at >= end:
                    break
                cuts[slot].append((max(start - at, 0), min(end - at, len(slot.text)), label))
                label = ""
        return cuts


def _merge(cuts: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Join overlapping cuts. A secret's label wins, then the longest cut's."""
    merged: list[tuple[int, int, list[tuple[int, int, str]]]] = []
    for cut in sorted(set(cuts)):
        if merged and cut[0] < merged[-1][1]:
            start, end, group = merged[-1]
            merged[-1] = (start, max(end, cut[1]), [*group, cut])
        else:
            merged.append((cut[0], cut[1], [cut]))
    return [
        (start, end, max(group, key=lambda c: (c[2] == SECRET, bool(c[2]), c[1] - c[0]))[2])
        for start, end, group in merged
    ]


def _attribute_slot(item: Any) -> _Slot:
    def write(text: str) -> None:
        item.text = text
        if hasattr(item, "orig"):  # the text before Docling's clean-up
            item.orig = text

    return _Slot(item.text, write)


def _link_slot(item: Any) -> _Slot:
    def drop(_: str) -> None:
        item.hyperlink = None  # an address with a piece missing is no use

    return _Slot(str(item.hyperlink), drop)


def _text_items(doc: "DoclingDocument") -> Iterator[Any]:
    """In reading order, then those the document's tree does not reach."""
    from docling_core.types.doc import ContentLayer, TextItem

    seen: set[str] = set()
    for item, _ in doc.iterate_items(
        traverse_pictures=True, included_content_layers=set(ContentLayer)
    ):
        if isinstance(item, TextItem) and item.self_ref not in seen:
            seen.add(item.self_ref)
            yield item
    yield from (item for item in doc.texts if item.self_ref not in seen)


def _add_table(text: _Text, table: "TableItem") -> None:
    """Rows as `a: b: c`, then each cell after its column's header: a password or a number is
    often only recognizable by the name next to it or above it."""
    cells = [(cell, _attribute_slot(cell)) for cell in table.data.table_cells]
    rows: dict[int, list[_Slot]] = defaultdict(list)
    headers: dict[int, _Slot] = {}
    for cell, slot in cells:
        rows[cell.start_row_offset_idx].append(slot)
        if cell.column_header or cell.start_row_offset_idx == 0:
            for column in range(cell.start_col_offset_idx, cell.end_col_offset_idx):
                headers[column] = slot  # the lowest header row wins
    for _, row in sorted(rows.items()):
        for i, slot in enumerate(row):
            if i:
                text.add(": ")
            text.add(slot)
        text.add("\n")
    for cell, slot in cells:
        header = headers.get(cell.start_col_offset_idx)
        if header and header is not slot and header.text and slot.text:
            text.add(header)
            text.add(": ")
            text.add(slot)
            text.add("\n")


def _document_text(doc: "DoclingDocument") -> _Text:
    from docling_core.types.doc import InlineGroup

    text = _Text()
    links: list[_Slot] = []
    inline_parent: str | None = None
    for item in _text_items(doc):
        parent = item.parent.resolve(doc) if item.parent else None
        inline = parent.self_ref if isinstance(parent, InlineGroup) else None
        # The runs of one paragraph ("password: **hunter22**") are one line, as in the chunks.
        if inline is None or inline != inline_parent:
            text.add("\n")
        inline_parent = inline
        text.add(_attribute_slot(item))
        if item.hyperlink:
            links.append(_link_slot(item))
    text.add("\n")
    for table in doc.tables:
        _add_table(text, table)
    for graph_item in (*doc.key_value_items, *doc.form_items):
        for cell in graph_item.graph.cells:
            text.add(_attribute_slot(cell))
            text.add("\n")
    for link in links:
        text.add(link)
        text.add("\n")
    return text


class DocumentRedactor:
    def __init__(self, secrets: SecretGuard, pii: PiiGuard) -> None:
        self.secrets = secrets
        self.pii = pii

    def redact(self, doc: "DoclingDocument") -> Counter[str]:
        """Edits `doc`. Returns how many findings of each kind were removed, never the values."""
        text = _document_text(doc)
        whole = str(text)
        spans = [(start, end, SECRET) for start, end in self.secrets.find(whole)]
        spans += self.pii.find_critical(whole)

        removed: Counter[str] = Counter()
        for slot, cuts in text.cuts(_merge(spans)).items():
            new = slot.text
            for start, end, label in reversed(_merge(cuts)):
                new = f"{new[:start]}{f'<{label}>' if label else ''}{new[end:]}"
                if label:
                    removed[label] += 1
            slot.write(new)
        return removed
