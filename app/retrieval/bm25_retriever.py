"""
BM25 Retriever — sparse keyword-based retrieval using BM25 Okapi.
"""
import logging
from rank_bm25 import BM25Okapi
from app.processing.chunker import DocumentChunk

logger = logging.getLogger(__name__)


class BM25Retriever:
    """
    In-memory BM25 index for sparse keyword retrieval.
    Complements the dense vector search for hybrid retrieval.
    """

    def __init__(self):
        # doc_id → list of (chunk_text, metadata)
        self._documents: dict[str, list[tuple[str, dict]]] = {}
        # Flattened corpus for BM25
        self._corpus: list[tuple[str, dict]] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi = None
        self._dirty = True  # Rebuild index flag

    def add_documents(self, document_id: str, chunks: list[DocumentChunk]):
        """
        Add document chunks to the BM25 index.

        Args:
            document_id: Unique document identifier.
            chunks: List of DocumentChunk objects.
        """
        doc_entries = [(chunk.text, chunk.metadata) for chunk in chunks]
        self._documents[document_id] = doc_entries
        self._dirty = True

        logger.info(
            f"Added {len(chunks)} chunks for document '{document_id}' to BM25 index."
        )

    def _rebuild_index(self):
        """Rebuild the BM25 index from all stored documents."""
        self._corpus = []
        self._tokenized_corpus = []

        for doc_id, entries in self._documents.items():
            for text, metadata in entries:
                self._corpus.append((text, metadata))
                self._tokenized_corpus.append(self._tokenize(text))

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

        self._dirty = False
        logger.info(f"Rebuilt BM25 index with {len(self._corpus)} chunks.")

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace tokenization with lowercasing."""
        return text.lower().split()

    def search(
        self,
        query: str,
        k: int = 10,
        document_ids: list[str] = None,
    ) -> list[dict]:
        """
        Perform BM25 keyword search.

        Args:
            query: Search query.
            k: Number of results to return.
            document_ids: Optional filter to specific documents.

        Returns:
            List of dicts with 'text', 'metadata', 'score'.
        """
        if self._dirty:
            self._rebuild_index()

        if not self._bm25 or not self._corpus:
            logger.warning("BM25 index is empty, returning no results.")
            return []

        tokenized_query = self._tokenize(query)
        scores = self._bm25.get_scores(tokenized_query)

        # Pair scores with documents
        scored_docs = list(zip(scores, self._corpus))

        # Filter by document_ids if specified
        if document_ids:
            scored_docs = [
                (score, (text, meta))
                for score, (text, meta) in scored_docs
                if meta.get("document_id") in document_ids
            ]

        # Sort by score descending and take top k
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        top_docs = scored_docs[:k]

        results = []
        for score, (text, metadata) in top_docs:
            if score > 0:  # Only return docs with non-zero score
                results.append({
                    "text": text,
                    "metadata": metadata,
                    "score": float(score),
                })

        logger.info(f"BM25 search returned {len(results)} results.")
        return results

    def delete_document(self, document_id: str):
        """Remove a document from the BM25 index."""
        if document_id in self._documents:
            del self._documents[document_id]
            self._dirty = True
            logger.info(f"Removed document '{document_id}' from BM25 index.")


# Global instance
bm25_retriever = BM25Retriever()
