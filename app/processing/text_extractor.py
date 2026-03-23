"""
Text Extractor — extract raw text from PDF, DOCX, and TXT files.
"""
import io
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def extract_text(file_bytes: bytes, filename: str) -> str:
    """
    Extract text content from a file based on its extension.

    Supports:
        - .pdf  (via PyMuPDF / fitz)
        - .docx (via python-docx)
        - .txt  (plain text)

    Args:
        file_bytes: Raw file content.
        filename: Original filename (used to determine type).

    Returns:
        Extracted text string.

    Raises:
        ValueError: If file type is not supported.
    """
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if extension == "pdf":
        return _extract_pdf(file_bytes)
    elif extension == "docx":
        return _extract_docx(file_bytes)
    elif extension == "txt":
        return _extract_txt(file_bytes)
    else:
        raise ValueError(
            f"Unsupported file type: .{extension}. Supported: .pdf, .docx, .txt"
        )


def _extract_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file using PyMuPDF."""
    try:
        import fitz  # PyMuPDF

        text_parts = []
        with fitz.open(stream=file_bytes, filetype="pdf") as doc:
            for page_num, page in enumerate(doc):
                page_text = page.get_text("text")
                if page_text.strip():
                    text_parts.append(page_text)
                    logger.debug(f"Extracted {len(page_text)} chars from page {page_num + 1}")

        full_text = "\n\n".join(text_parts)
        logger.info(f"Extracted {len(full_text)} characters from PDF ({len(text_parts)} pages).")
        return full_text

    except Exception as e:
        logger.error(f"PDF extraction failed: {e}")
        raise


def _extract_docx(file_bytes: bytes) -> str:
    """Extract text from a DOCX file using python-docx."""
    try:
        from docx import Document

        doc = Document(io.BytesIO(file_bytes))
        text_parts = []

        for para in doc.paragraphs:
            if para.text.strip():
                text_parts.append(para.text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    text_parts.append(row_text)

        full_text = "\n\n".join(text_parts)
        logger.info(f"Extracted {len(full_text)} characters from DOCX.")
        return full_text

    except Exception as e:
        logger.error(f"DOCX extraction failed: {e}")
        raise


def _extract_txt(file_bytes: bytes) -> str:
    """Extract text from a plain text file."""
    try:
        # Try UTF-8 first, fall back to latin-1
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1")

        logger.info(f"Extracted {len(text)} characters from TXT.")
        return text

    except Exception as e:
        logger.error(f"TXT extraction failed: {e}")
        raise
