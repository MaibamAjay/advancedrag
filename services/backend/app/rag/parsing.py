"""Docling conversion (worker only: the API image does not install Docling).

PDF gets layout analysis, reading order, table structure and, when
DOCLING_OCR=true, OCR for scanned pages. DOCX, PPTX, HTML and Markdown use
Docling's format backends; `.txt` is read as Markdown.
"""

import logging
from io import BytesIO
from pathlib import PurePath
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from docling.document_converter import DocumentConverter
    from docling_core.types.doc import DoclingDocument


logger = logging.getLogger(__name__)


class ParseError(Exception):
    """The file could not be converted; the message is shown to the user."""


def make_converter(ocr: bool) -> "DocumentConverter":
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    # RapidOCR on ONNX Runtime: its models ship inside the rapidocr package (no download),
    # and its PyTorch backend cannot load them under torch's weights_only default.
    pdf_options = PdfPipelineOptions(
        do_ocr=ocr,
        do_table_structure=True,
        ocr_options=RapidOcrOptions(backend="onnxruntime"),
    )
    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.PPTX,
            InputFormat.HTML,
            InputFormat.MD,
        ],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options)},
    )


def warm_up(converter: "DocumentConverter") -> None:
    """Load the PDF pipeline's models now (downloads them on first run) instead of per task."""
    from docling.datamodel.base_models import InputFormat

    converter.initialize_pipeline(InputFormat.PDF)


def convert(
    converter: "DocumentConverter", data: bytes, filename: str, max_pages: int
) -> "DoclingDocument":
    from docling.datamodel.base_models import ConversionStatus
    from docling_core.types.io import DocumentStream

    name = PurePath(filename).name or "document"
    if name.lower().endswith(".txt"):
        name = name[:-4] + ".md"
    try:
        result = converter.convert(
            DocumentStream(name=name, stream=BytesIO(data)),
            max_num_pages=max_pages,
            raises_on_error=False,
        )
    except Exception as exc:  # Docling raises various types for unreadable input
        logger.warning("docling raised %s: %s", type(exc).__name__, str(exc)[:300])
        raise ParseError(_unreadable(name)) from exc

    if result.status not in (ConversionStatus.SUCCESS, ConversionStatus.PARTIAL_SUCCESS):
        details = "; ".join(e.error_message for e in result.errors if e.error_message)
        logger.warning("docling conversion %s: %s", result.status.value, details[:300])
        if result.input.page_count > max_pages:
            raise ParseError(f"The document has more than {max_pages} pages.")
        raise ParseError(_unreadable(name))
    return result.document


def _unreadable(name: str) -> str:
    kind = PurePath(name).suffix.lstrip(".").upper() or "supported"
    return (
        f"Could not read the file. It may be damaged, password-protected "
        f"or not a valid {kind} file."
    )
