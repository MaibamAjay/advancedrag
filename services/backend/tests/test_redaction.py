"""Secrets and critical PII are removed from the parsed document, before chunking: real Docling
(Markdown and HTML need no models), Betterleaks and Presidio."""

import pytest

from app.guardrails.pii import WINDOW_CHARS
from app.guardrails.secrets import SecretGuard, SecretMatch
from app.rag.chunking import context_text, structural_chunks
from app.rag.parsing import convert, make_converter
from app.rag.redaction import DocumentRedactor

CARD = "4111 1111 1111 1111"
PEM_LINES = [
    f"MIIEpAIBAAKCAQEA7bq{i}dXkP9sLwQzR4tYvN8mJhG3fDcSa1ZxWe5Vu2Bn{i}dKoIp6" for i in range(3)
]


@pytest.fixture(scope="module")
def converter():
    return make_converter(ocr=False)


@pytest.fixture
def clean(redactor: DocumentRedactor, converter):
    def run(source: str, filename: str = "a.md") -> tuple[str, dict[str, int]]:
        """(everything that would be embedded, what was removed)"""
        doc = convert(converter, source.encode(), filename, 10)
        removed = redactor.redact(doc)
        return "\n\n".join(context_text(c) for c in structural_chunks(doc)), dict(removed)

    return run


def test_secrets_are_removed_and_the_text_around_them_stays(clean) -> None:
    invented = "abcd" + "1234" + "efgh"  # in parts: the repository scan reads this file
    text, removed = clean(
        "# Setup, password: headpw99x\n\nThe VPN uses password: hunter22 for é guests.\n\n"
        "- api_key: zz9988776655\n- Ask Dana Lee\n\n```\nSECRET_KEY=" + invented + "\n```\n"
    )
    for secret in ("headpw99x", "hunter22", "zz9988776655", invented):
        assert secret not in text
    assert "Setup, password: <SECRET>" in text
    assert "The VPN uses password: <SECRET> for é guests." in text
    assert "SECRET_KEY=<SECRET>" in text
    assert removed == {"SECRET": 4}


def test_secret_split_by_formatting_is_found(clean) -> None:
    text, _ = clean("Log in with password: **hunter22** today.")
    assert text == "Log in with password: **<SECRET>** today."


def test_secret_is_removed_where_it_is_repeated_without_its_name(clean) -> None:
    text, _ = clean("password: hunter22\n\nThen type hunter22 again, not hunter221.")
    assert "Then type <SECRET> again, not hunter221." in text


def test_table_cells_are_read_with_their_header_and_row(clean) -> None:
    text, removed = clean(
        "| User | Password | SSN |\n| --- | --- | --- |\n| bob | hunter23x | 536-22-1845 |\n\n"
        "Other\n\n| Setting | Value |\n| --- | --- |\n| Password | hunter24x |\n"
    )
    assert "| bob | <SECRET> | <US_SSN> |" in text
    assert "| Password | <SECRET> |" in text
    assert removed == {"SECRET": 2, "US_SSN": 1}


def test_link_with_a_secret_is_dropped(clean) -> None:
    text, _ = clean(
        "See [the page](https://example.org/x?api_key=q1w2e3r4t5y6) and [docs](https://example.org/d)."
    )
    assert text == "See the page and [docs](https://example.org/d)."


def test_rich_html_table_cell(clean) -> None:
    text, _ = clean(
        "<table><tr><th>a</th><th>b</th></tr><tr><td>x</td><td><p>password: nested12345</p>"
        "<ul><li>y</li></ul></td></tr></table>",
        "a.html",
    )
    assert "nested12345" not in text and "password: <SECRET>" in text


@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_whole_private_key_is_removed(clean, separator: str) -> None:
    """In one block, or with every line in a paragraph of its own."""
    key = separator.join(
        ["-----BEGIN RSA PRIVATE KEY-----", *PEM_LINES, "-----END RSA PRIVATE KEY-----"]
    )
    text, _ = clean(f"Before\n\n{key}\n\nAfter")
    assert "MII" not in text and "PRIVATE KEY" not in text
    assert text.startswith("Before") and text.endswith("After") and text.count("<SECRET>") == 1


def test_critical_pii_is_removed_and_contacts_stay(clean) -> None:
    text, removed = clean(
        f"Dana Lee (dana.lee@example.com, +1 415 555 0132) paid with card {CARD}.\n\n"
        "Refund to IBAN DE89370400440532013000. Her bank account number is 123456789012."
    )
    assert "Dana Lee (dana.lee@example.com, +1 415 555 0132) paid with card <CREDIT_CARD>." in text
    assert "Refund to IBAN <IBAN_CODE>. Her bank account number is <US_BANK_NUMBER>." in text
    assert removed == {"CREDIT_CARD": 1, "IBAN_CODE": 1, "US_BANK_NUMBER": 1}


def test_text_inside_a_picture_is_checked(redactor: DocumentRedactor) -> None:
    from docling_core.types.doc import DocItemLabel, DoclingDocument

    doc = DoclingDocument(name="screenshot")
    picture = doc.add_picture()
    for line in ("Guest wifi", "password: hunter22", f"Card {CARD}"):
        doc.add_text(DocItemLabel.TEXT, line, parent=picture)
    assert redactor.redact(doc) == {"SECRET": 1, "CREDIT_CARD": 1}
    [chunk] = structural_chunks(doc)
    assert chunk.text == "Guest wifi\npassword: <SECRET>\nCard <CREDIT_CARD>"


def test_ordinary_document_is_unchanged(redactor: DocumentRedactor, converter) -> None:
    source = (
        "# Passwords\n\nPasswords must be at least 14 characters long. Order 123456789012.\n\n"
        "| Plan | Price |\n| --- | --- |\n| Basic | 1200 |\n\nThe NHS is open.\n\n"
        + "Filler text about refunds. " * 10
        + "\n\nCall 9876543210.\n"  # a valid NHS checksum, far from the word
    )
    doc = convert(converter, source.encode(), "a.md", 10)
    before = doc.model_dump_json()
    assert not redactor.redact(doc)
    assert doc.model_dump_json() == before


def test_numbers_are_found_anywhere_in_a_long_document(redactor: DocumentRedactor) -> None:
    for padding in range(WINDOW_CHARS - 40, WINDOW_CHARS + 10, 5):
        text = "word " * (padding // 5) + f"{CARD} " + "word " * 1200
        start = text.index("4")
        found = redactor.pii.find_critical(text)
        assert (start, start + len(CARD), "CREDIT_CARD") in found
    unbroken = "x" * (3 * WINDOW_CHARS)
    assert redactor.pii.find_critical(unbroken) == []


def test_a_finding_that_cannot_be_located_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    guard = SecretGuard()
    monkeypatch.setattr(guard._scanner, "matches", lambda _: [SecretMatch("key: abc", "abc")])
    with pytest.raises(RuntimeError) as error:
        guard.find("something else")
    assert "abc" not in str(error.value)
