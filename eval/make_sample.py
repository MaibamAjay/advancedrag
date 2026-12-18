# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Regenerate eval/sample.pdf: `python eval/make_sample.py`.

A 3-page employee handbook with numbered sections, one topic per page block, so
evaluation questions can name the page their answer is on. Standard library only.
"""

import textwrap
from pathlib import Path

HERE = Path(__file__).parent

PAGES: list[list[tuple[str, list[str]]]] = [
    [
        (
            "1. Working hours",
            [
                "Core working hours at Acme Robotics are from 10:00 to 15:00, Monday to Friday. "
                "Outside the core hours, employees choose when to start between 07:00 and 10:00.",
                "Overtime must be approved in advance by the team lead and is compensated with "
                "time off within the following three months.",
            ],
        ),
        (
            "2. Annual leave",
            [
                "Every full-time employee receives 28 days of paid annual leave per calendar "
                "year. Part-time employees receive leave in proportion to their working days.",
                "Leave of more than five consecutive days must be requested in the HR portal "
                "at least three weeks in advance.",
            ],
        ),
    ],
    [
        (
            "3. Travel expenses",
            [
                "Business travel must be booked through the corporate travel desk. Receipts "
                "are submitted in the expense tool within 30 days after the trip.",
                "The daily meal allowance is 45 EUR for domestic trips and 70 EUR for trips "
                "abroad. Taxis are reimbursed only when no public transport is available.",
            ],
        ),
        (
            "4. Equipment",
            [
                "Each employee receives a laptop, a monitor and a headset on their first day. "
                "Laptops are replaced every 36 months, or earlier if they fail.",
                "Lost or stolen equipment must be reported to the IT service desk on the same day.",
            ],
        ),
    ],
    [
        (
            "5. Information security",
            [
                "Passwords must be at least 14 characters long, and multi-factor "
                "authentication is mandatory for every company account.",
                "Security incidents, including phishing emails that were clicked, must be "
                "reported to the security team within one hour.",
            ],
        ),
        (
            "6. Parental leave",
            [
                "Parents receive 16 weeks of fully paid parental leave, which can be taken "
                "within the first two years after the birth or adoption of a child.",
            ],
        ),
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(page_number: int, sections: list[tuple[str, list[str]]]) -> str:
    ops, y = ["BT"], 760

    def line(font: str, size: int, text: str) -> None:
        nonlocal y
        y -= size + 6
        if text:
            ops.append(f"/{font} {size} Tf 1 0 0 1 60 {y} Tm ({_escape(text)}) Tj")

    if page_number == 1:
        line("F2", 20, "Acme Robotics Employee Handbook")
        line("F1", 10, "")
    for heading, paragraphs in sections:
        line("F1", 10, "")
        line("F2", 14, heading)
        line("F1", 10, "")
        for paragraph in paragraphs:
            for text in textwrap.wrap(paragraph, 95):
                line("F1", 10, text)
            line("F1", 10, "")
    y = 40
    ops.append(f"/F1 9 Tf 1 0 0 1 290 {y} Tm (Page {page_number}) Tj")
    ops.append("ET")
    return "\n".join(ops)


def make_pdf(path: Path) -> None:
    objects: list[bytes] = []

    def add(body: str) -> int:
        objects.append(body.encode("latin-1"))
        return len(objects)

    catalog, pages_obj = add(""), add("")
    font1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font2 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    page_ids = []
    for number, sections in enumerate(PAGES, start=1):
        stream = _content_stream(number, sections)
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


if __name__ == "__main__":
    make_pdf(HERE / "sample.pdf")
    print("wrote", HERE / "sample.pdf")
