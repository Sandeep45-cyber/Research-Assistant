"""
Embedder — generate vector embeddings for document chunks.
"""
import logging
from sentence_transformers import SentenceTransformer
from app.config import settings
from app.processing.chunker import DocumentChunk

logger = logging.getLogger(__name__)

# Lazy-loaded global model instance
_model: SentenceTransformer = None


def _get_model() -> SentenceTransformer:
    """Lazy-load the embedding model."""
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model_name}...")
        _model = SentenceTransformer(settings.embedding_model_name)
        logger.info("Embedding model loaded successfully.")
    return _model


def generate_embeddings(chunks: list[DocumentChunk], batch_size: int = 64) -> list[list[float]]:
    """
    Generate embeddings for a list of document chunks.

    Args:
        chunks: List of DocumentChunk objects.
        batch_size: Number of chunks to embed at once.

    Returns:
        List of embedding vectors (list of floats) in same order as chunks.
    """
    model = _get_model()
    texts = [chunk.text for chunk in chunks]

    logger.info(f"Generating embeddings for {len(texts)} chunks (batch_size={batch_size})...")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    # Convert numpy arrays to lists for JSON serialization
    embedding_list = [emb.tolist() for emb in embeddings]

    logger.info(
        f"Generated {len(embedding_list)} embeddings "
        f"(dim={len(embedding_list[0]) if embedding_list else 0})."
    )

    return embedding_list


def generate_query_embedding(query: str) -> list[float]:
    """
    Generate embedding for a single query string.

    Args:
        query: Search query text.

    Returns:
        Embedding vector as list of floats.
    """
    model = _get_model()
    embedding = model.encode(query, convert_to_numpy=True)
    return embedding.tolist()
