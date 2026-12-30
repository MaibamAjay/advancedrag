"""split_to_fit at every level, tables, headings budget, overlap; structural chunks from Docling."""

from itertools import pairwise

import pytest

from app.rag.chunking import (
    ApproxTokenCounter,
    Chunk,
    context_text,
    split_to_fit,
)

TOK = ApproxTokenCounter()  # word = ceil(len/4) tokens, punctuation = 1, 2 special tokens


def total_tokens(chunk: Chunk) -> int:
    return TOK.count(context_text(chunk)) + TOK.special_tokens


def words(n: int, word: str = "word") -> str:
    return " ".join([word] * n)  # "word" = 1 token each


def assert_fits(pieces: list[Chunk], max_tokens: int) -> None:
    for piece in pieces:
        assert total_tokens(piece) <= max_tokens, piece.text


def test_counter_is_additive_over_whitespace() -> None:
    a, b = "Hello, world.", "Second line here!"
    assert TOK.count(f"{a}\n\n{b}") == TOK.count(a) + TOK.count(b)


def test_chunk_that_fits_is_returned_unchanged() -> None:
    chunk = Chunk(text=words(10), headings=("Intro",), page_from=1, page_to=1)
    assert split_to_fit(chunk, 64, TOK) == [chunk]


def test_split_by_paragraphs_packs_whole_paragraphs() -> None:
    paragraphs = [words(20) for _ in range(5)]  # 20 tokens each
    chunk = Chunk(text="\n\n".join(paragraphs), page_from=2, page_to=3)
    pieces = split_to_fit(chunk, 50, TOK)  # budget 48: two paragraphs per piece
    assert [p.text.count("\n\n") for p in pieces] == [1, 1, 0]
    assert all(p.page_from == 2 and p.page_to == 3 for p in pieces)
    assert_fits(pieces, 50)


def test_split_by_lines_when_a_paragraph_is_too_long() -> None:
    paragraph = "\n".join(words(15) for _ in range(4))  # one paragraph, 4 lines of 15
    pieces = split_to_fit(Chunk(text=paragraph), 34, TOK)  # budget 32: two lines per piece
    assert len(pieces) == 2
    assert all(p.text.count("\n") == 1 for p in pieces)
    assert_fits(pieces, 34)


def test_split_by_sentences_when_a_line_is_too_long() -> None:
    sentence = words(9) + " end."  # 10 + 1 tokens
    line = " ".join([sentence] * 4)  # one line, 4 sentences
    pieces = split_to_fit(Chunk(text=line), 26, TOK)  # budget 24: two sentences per piece
    assert len(pieces) == 2
    assert all(p.text.endswith("end.") for p in pieces)
    assert_fits(pieces, 26)


def test_split_by_words_when_a_sentence_is_too_long() -> None:
    sentence = words(50)  # no punctuation: one 50-token sentence
    pieces = split_to_fit(Chunk(text=sentence), 22, TOK)  # budget 20
    assert [TOK.count(p.text) for p in pieces] == [20, 20, 10]
    assert_fits(pieces, 22)


def test_split_by_tokens_when_a_word_is_too_long() -> None:
    long_word = "x" * 200  # 50 tokens, one word
    pieces = split_to_fit(Chunk(text=f"short {long_word} short"), 22, TOK)
    assert "".join(p.text.replace(" ", "") for p in pieces) == f"short{long_word}short"
    assert_fits(pieces, 22)


def test_headings_use_part_of_the_budget_and_are_kept_on_every_piece() -> None:
    headings = ("Chapter one", "Section about things")  # 3 + 5 = 8 tokens with the separator
    chunk = Chunk(text="\n\n".join(words(10) for _ in range(6)), headings=headings)
    pieces = split_to_fit(chunk, 32, TOK)  # 32 - 2 special - 8 headings = 22 for text
    assert len(pieces) == 3  # two 10-token paragraphs per piece
    assert all(p.headings == headings for p in pieces)
    assert all(context_text(p).startswith("Chapter one\nSection about things\n\n") for p in pieces)
    assert_fits(pieces, 32)


def test_very_long_heading_path_drops_outer_levels() -> None:
    headings = (words(40), "Inner")
    pieces = split_to_fit(Chunk(text=words(10), headings=headings), 48, TOK)
    assert pieces[0].headings == ("Inner",)
    assert_fits(pieces, 48)


def test_table_split_by_rows_repeats_header() -> None:
    header = "| Name | Value |\n| --- | --- |"
    rows = [f"| item{i} | {words(6)} |" for i in range(12)]
    chunk = Chunk(text="\n".join([header, *rows]), is_table=True, page_from=4, page_to=4)
    pieces = split_to_fit(chunk, 60, TOK)
    assert len(pieces) > 1
    for piece in pieces:
        assert piece.text.startswith(header + "\n")
        assert piece.is_table
    body_rows = [line for p in pieces for line in p.text.split("\n")[2:]]
    assert body_rows == rows  # every row exactly once, in order
    assert_fits(pieces, 60)


def test_overlap_repeats_the_tail_of_the_previous_piece() -> None:
    text = "\n\n".join(f"para{i} " + words(19) for i in range(4))
    pieces = split_to_fit(Chunk(text=text), 46, TOK, overlap_tokens=4)
    assert len(pieces) >= 2
    for prev, cur in pairwise(pieces):
        assert cur.text.startswith(TOK.tail(prev.text, 4))
    assert_fits(pieces, 46)


def test_compact_markdown_table() -> None:
    from app.rag.chunking import compact_markdown_table

    padded = "| A      | B \\| c   |\n|--------|:---------:|\n| 1      | 2         |"
    assert compact_markdown_table(padded) == "| A | B \\| c |\n| --- | --- |\n| 1 | 2 |"


def test_max_tokens_too_small_is_an_error() -> None:
    with pytest.raises(ValueError):
        split_to_fit(Chunk(text="hello"), 2, TOK)


def test_structural_chunks_follow_sections_and_render_tables_as_markdown() -> None:
    from docling.document_converter import DocumentConverter
    from docling_core.types.io import DocumentStream

    from app.rag.chunking import structural_chunks

    markdown = (
        "# Guide\n\n## Install\n\nRun the installer.\n\nThen restart.\n\n"
        "## Prices\n\n| Plan | Price |\n| --- | --- |\n| Basic | 5 |\n| Pro | 20 |\n\n"
        "## Support\n\nEmail us.\n"
    )
    from io import BytesIO

    doc = (
        DocumentConverter()
        .convert(DocumentStream(name="guide.md", stream=BytesIO(markdown.encode())))
        .document
    )
    chunks = structural_chunks(doc)
    by_section = {c.headings[-1]: c for c in chunks if c.headings}
    assert by_section["Install"].text == "Run the installer.\n\nThen restart."
    assert by_section["Install"].headings == ("Guide", "Install")
    table = by_section["Prices"]
    assert table.is_table
    assert table.text.split("\n")[:3] == ["| Plan | Price |", "| --- | --- |", "| Basic | 5 |"]
    assert by_section["Support"].text == "Email us."
    # no chunk mixes two sections
    assert not any("Email us" in c.text and "installer" in c.text for c in chunks)


def test_text_inside_a_picture_follows_its_caption_and_is_not_a_heading() -> None:
    from docling_core.types.doc import BoundingBox, DocItemLabel, DoclingDocument, ProvenanceItem

    from app.rag.chunking import structural_chunks

    doc = DoclingDocument(name="report")
    doc.add_heading("Sales", level=1)
    doc.add_text(DocItemLabel.TEXT, "Before the chart.")
    caption = doc.add_text(DocItemLabel.CAPTION, "Figure 1: Revenue.")
    prov = ProvenanceItem(page_no=3, bbox=BoundingBox(l=0, t=0, r=1, b=1), charspan=(0, 0))
    chart = doc.add_picture(caption=caption, prov=prov)
    doc.add_heading("Revenue by region", level=1, parent=chart)
    doc.add_text(DocItemLabel.TEXT, "Norway", parent=chart)
    doc.add_list_item("2100", parent=doc.add_list_group(parent=chart))
    doc.add_picture()  # a photo without text adds nothing
    doc.add_text(DocItemLabel.TEXT, "After the chart.")

    [chunk] = structural_chunks(doc)
    assert chunk.headings == ("Sales",)
    assert chunk.text == (
        "Before the chart.\n\nFigure 1: Revenue.\n\n"
        "Revenue by region\nNorway\n2100\n\nAfter the chart."
    )
    assert (chunk.page_from, chunk.page_to) == (3, 3)
