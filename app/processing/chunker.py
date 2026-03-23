"""
Chunker — split extracted text into overlapping chunks for embedding.
"""
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import settings

logger = logging.getLogger(__name__)


class DocumentChunk:
    """Represents a single chunk of a document."""

    def __init__(self, text: str, metadata: dict):
        self.text = text
        self.metadata = metadata

    def __repr__(self):
        return f"DocumentChunk(len={len(self.text)}, chunk_index={self.metadata.get('chunk_index')})"


def chunk_text(
    text: str,
    document_id: str,
    filename: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[DocumentChunk]:
    """
    Split text into overlapping chunks using RecursiveCharacterTextSplitter.

    Args:
        text: Raw extracted text.
        document_id: Unique document identifier.
        filename: Source filename.
        chunk_size: Max characters per chunk (default from config).
        chunk_overlap: Overlap between chunks (default from config).

    Returns:
        List of DocumentChunk objects with metadata.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    raw_chunks = splitter.split_text(text)

    chunks = []
    for idx, chunk_text_content in enumerate(raw_chunks):
        chunk = DocumentChunk(
            text=chunk_text_content,
            metadata={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": idx,
                "total_chunks": len(raw_chunks),
                "chunk_size": len(chunk_text_content),
            },
        )
        chunks.append(chunk)

    logger.info(
        f"Split document '{document_id}' into {len(chunks)} chunks "
        f"(size={chunk_size}, overlap={chunk_overlap})."
    )

    return chunks
