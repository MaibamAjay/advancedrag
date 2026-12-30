"""Real Docling PDF conversion and the real BGE tokenizer. Downloads models on first run.

Run with: uv run pytest -m slow
"""

from pathlib import Path

import pytest

from app.config import WorkerSettings
from app.rag.chunking import HfTokenCounter, context_text, structural_chunks
from app.rag.parsing import convert, make_converter
from app.worker.ingest import chunk_document

pytestmark = pytest.mark.slow

FIXTURES = Path(__file__).parent / "fixtures"
MAX_TOKENS = 512


@pytest.fixture(scope="module")
def tokenizer() -> HfTokenCounter:
    return HfTokenCounter.from_pretrained("BAAI/bge-base-en-v1.5")


def test_pdf_chunks_follow_sections_and_fit_512_tokens(tokenizer: HfTokenCounter) -> None:
    settings = WorkerSettings(chunk_max_tokens=MAX_TOKENS, docling_ocr=False)
    doc = convert(
        make_converter(ocr=False), (FIXTURES / "sections.pdf").read_bytes(), "sections.pdf", 500
    )
    assert doc.num_pages() == 2
    chunks = chunk_document(doc, settings, tokenizer)

    for chunk in chunks:
        total = tokenizer.count(context_text(chunk)) + tokenizer.special_tokens
        assert total <= MAX_TOKENS, (total, chunk.headings)
        assert chunk.page_from is not None and chunk.page_to is not None

    by_section: dict[str, list[str]] = {}
    for chunk in chunks:
        if chunk.headings:
            by_section.setdefault(chunk.headings[-1], []).append(chunk.text)
    leave, travel, remote = (
        by_section["1. Leave policy"],
        by_section["2. Travel and expenses"],
        by_section["3. Remote work"],
    )
    assert len(travel) > 1, "the long section is split into several pieces"
    assert all("Rule" in text for text in travel)
    assert not any("Rule" in text for text in leave + remote), "no chunk crosses a section"
    assert any("twenty five days" in text for text in leave)
    assert any("three days per week" in text for text in remote)


def test_scanned_pdf_text_comes_from_ocr() -> None:
    doc = convert(
        make_converter(ocr=True), (FIXTURES / "scanned.pdf").read_bytes(), "scanned.pdf", 500
    )
    text = doc.export_to_markdown().lower()
    assert "safety inspection" in text
    assert "extinguishers" in text


def test_text_inside_a_chart_reaches_the_chunks() -> None:
    doc = convert(make_converter(ocr=True), (FIXTURES / "chart.pdf").read_bytes(), "chart.pdf", 500)
    assert doc.pictures, "the layout model sees the chart as a picture"
    chunks = structural_chunks(doc)
    text = "\n".join(chunk.text for chunk in chunks)
    for label in ("Zebra revenue by region", "Norway", "Kenya", "Peru", "2940"):
        assert text.count(label) == 1, label
    assert not any("Zebra" in heading for chunk in chunks for heading in chunk.headings)
