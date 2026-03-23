"""
Vector Store — ChromaDB operations for dense retrieval.
"""
import logging
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.processing.chunker import DocumentChunk

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages document embeddings in ChromaDB for dense similarity search."""

    COLLECTION_NAME = "research_documents"

    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = None

    @property
    def collection(self):
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add_documents(
        self,
        document_id: str,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ):
        """
        Store document chunks and their embeddings.

        Args:
            document_id: Unique document identifier.
            chunks: List of DocumentChunk objects.
            embeddings: Corresponding embedding vectors.
        """
        ids = [f"{document_id}_chunk_{i}" for i in range(len(chunks))]
        documents = [chunk.text for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # ChromaDB has a batch limit; process in batches of 5000
        batch_size = 5000
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=ids[start:end],
                documents=documents[start:end],
                embeddings=embeddings[start:end],
                metadatas=metadatas[start:end],
            )

        logger.info(
            f"Added {len(chunks)} chunks for document '{document_id}' to vector store."
        )

    def similarity_search(
        self,
        query_embedding: list[float],
        k: int = 10,
        document_ids: list[str] = None,
    ) -> list[dict]:
        """
        Perform dense similarity search.

        Args:
            query_embedding: Query vector.
            k: Number of results to return.
            document_ids: Optional filter to specific documents.

        Returns:
            List of dicts with 'text', 'metadata', 'score'.
        """
        where_filter = None
        if document_ids:
            if len(document_ids) == 1:
                where_filter = {"document_id": document_ids[0]}
            else:
                where_filter = {"document_id": {"$in": document_ids}}

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        search_results = []
        if results and results["documents"] and results["documents"][0]:
            for doc, meta, distance in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                # ChromaDB cosine distance: 0 = identical, 2 = opposite
                # Convert to similarity score: 1 - (distance / 2)
                score = 1.0 - (distance / 2.0)
                search_results.append({
                    "text": doc,
                    "metadata": meta,
                    "score": score,
                })

        logger.info(f"Dense search returned {len(search_results)} results.")
        return search_results

    def delete_document(self, document_id: str):
        """Remove all chunks for a document from the vector store."""
        try:
            # Get all ids for this document
            results = self.collection.get(
                where={"document_id": document_id},
                include=[],
            )
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(
                    f"Deleted {len(results['ids'])} chunks for document '{document_id}'."
                )
        except Exception as e:
            logger.error(f"Failed to delete document from vector store: {e}")
            raise

    def get_document_count(self) -> int:
        """Return total number of chunks in the store."""
        return self.collection.count()


# Global instance
vector_store = VectorStore()
