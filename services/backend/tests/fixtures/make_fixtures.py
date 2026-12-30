"""Regenerate the PDF fixtures: `uv run python tests/fixtures/make_fixtures.py`.

- sections.pdf: a text PDF with numbered sections; section 2 is long enough to be split.
- scanned.pdf:  one page rendered as an image, no text layer (needs OCR).
- chart.pdf:    a page image with a bar chart, whose title and labels need OCR.
"""

import textwrap
from pathlib import Path

HERE = Path(__file__).parent

SECTIONS = [
    (
        "1. Leave policy",
        [
            "Every employee receives twenty five days of paid annual leave per calendar year. "
            "Unused leave can be carried over until the end of March of the following year.",
            "Requests for leave of more than five consecutive days must be approved by the team "
            "lead at least two weeks in advance.",
        ],
    ),
    (
        "2. Travel and expenses",
        [
            f"Rule {i}: travel expenses for trips booked under the corporate program are "
            "reimbursed within thirty days after the receipt is submitted in the expense tool. "
            "Meals are covered up to the daily allowance of the destination country, and taxis "
            "are allowed when public transport is not available after nine in the evening."
            for i in range(1, 13)
        ],
    ),
    (
        "3. Remote work",
        [
            "Employees may work remotely up to three days per week. The laptop, monitor and "
            "headset are provided by the company; internet costs are not reimbursed.",
        ],
    ),
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _pages() -> list[list[tuple[str, int, str]]]:
    """Lay out lines as (font, size, text) and break them into pages."""
    lines: list[tuple[str, int, str]] = [("F2", 20, "Employee Handbook"), ("F1", 10, "")]
    for heading, paragraphs in SECTIONS:
        lines += [("F1", 10, ""), ("F2", 14, heading), ("F1", 10, "")]
        for paragraph in paragraphs:
            lines += [("F1", 10, line) for line in textwrap.wrap(paragraph, 95)]
            lines.append(("F1", 10, ""))
    pages, current, y = [], [], 760
    for font, size, text in lines:
        step = size + 6
        if y - step < 60:
            pages.append(current)
            current, y = [], 760
        current.append((font, size, text))
        y -= step
    pages.append(current)
    return pages


def make_text_pdf(path: Path) -> None:
    pages = _pages()
    objects: list[bytes] = []

    def add(body: str | bytes) -> int:
        objects.append(body.encode("latin-1") if isinstance(body, str) else body)
        return len(objects)

    catalog = add("")  # placeholders, filled below
    pages_obj = add("")
    font1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font2 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    page_ids = []
    for page in pages:
        ops, y = ["BT"], 760
        for font, size, text in page:
            y -= size + 6
            if text:
                ops.append(f"/{font} {size} Tf 1 0 0 1 60 {y} Tm ({_escape(text)}) Tj")
        ops.append("ET")
        stream = "\n".join(ops)
        content = add(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        page_ids.append(
            add(
                f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font1} 0 R /F2 {font2} 0 R >> >> "
                f"/Contents {content} 0 R >>"
            )
        )
    kids = " ".join(f"{i} 0 R" for i in page_ids)
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()
    objects[pages_obj - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


def make_scanned_pdf(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(image)
    try:
        title, body = ImageFont.load_default(64), ImageFont.load_default(40)
    except TypeError:  # very old Pillow
        title = body = ImageFont.load_default()
    draw.text((150, 200), "Scanned Memo", fill="black", font=title)
    lines = [
        "The quarterly safety inspection is scheduled",
        "for the first Monday of October.",
        "All fire extinguishers must be checked",
        "and the results recorded in the logbook.",
    ]
    for i, line in enumerate(lines):
        draw.text((150, 400 + i * 70), line, fill="black", font=body)
    image.save(path, "PDF", resolution=200.0)


def make_chart_pdf(path: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1700, 2200), "white")
    draw = ImageDraw.Draw(image)
    body, label = ImageFont.load_default(40), ImageFont.load_default(44)
    draw.text((150, 200), "Sales grew in every region this year.", fill="black", font=body)
    draw.text((150, 260), "The chart below shows the revenue.", fill="black", font=body)
    draw.rectangle((150, 440, 1550, 1310), outline="black", width=4)
    draw.text((550, 480), "Zebra revenue by region", fill="black", font=label)
    draw.line((250, 560, 250, 1200, 1450, 1200), fill="black", width=4)
    bars = [("Norway", 420, "steelblue"), ("Kenya", 250, "orange"), ("Peru", 540, "green")]
    for i, (name, height, color) in enumerate(bars):
        x = 340 + i * 370
        draw.rectangle((x, 1200 - height, x + 200, 1200), fill=color)
        draw.text((x + 50, 1140 - height), str(height * 7), fill="black", font=label)
        draw.text((x + 20, 1220), name, fill="black", font=label)
    draw.text((550, 1340), "Figure 1: Revenue chart.", fill="black", font=body)
    draw.text((150, 1500), "Prices did not change during the year.", fill="black", font=body)
    image.save(path, "PDF", resolution=200.0)


if __name__ == "__main__":
    make_text_pdf(HERE / "sections.pdf")
    make_scanned_pdf(HERE / "scanned.pdf")
    make_chart_pdf(HERE / "chart.pdf")
    print("wrote sections.pdf, scanned.pdf and chart.pdf in", HERE)
