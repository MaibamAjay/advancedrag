"""Supported upload formats, shared by the API (validation) and the worker. No Docling here."""

from pathlib import PurePath

# Extension -> canonical content type. Docling converts all of these; .txt is read as Markdown.
SUPPORTED_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".html": "text/html",
    ".htm": "text/html",
    ".md": "text/markdown",
    ".markdown": "text/markdown",
    ".txt": "text/plain",
}


def content_type_for(filename: str) -> str | None:
    """The canonical content type for a supported filename, else None."""
    return SUPPORTED_TYPES.get(PurePath(filename).suffix.lower())
