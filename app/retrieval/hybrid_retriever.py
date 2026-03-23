"""
Hybrid Retriever — combines dense (vector) and sparse (BM25) retrieval
using Reciprocal Rank Fusion (RRF).
"""
import logging
from typing import Optional
from app.retrieval.vector_store import vector_store
from app.retrieval.bm25_retriever import bm25_retriever
from app.processing.embedder import generate_query_embedding

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines dense vector search (ChromaDB) and sparse BM25 keyword search
    using Reciprocal Rank Fusion (RRF) for superior retrieval quality.
    """

    def __init__(self, rrf_k: int = 60, dense_weight: float = 0.6, sparse_weight: float = 0.4):
        """
        Args:
            rrf_k: RRF smoothing constant (default 60 per original paper).
            dense_weight: Weight for dense retrieval scores.
            sparse_weight: Weight for sparse retrieval scores.
        """
        self.rrf_k = rrf_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight

    def retrieve(
        self,
        query: str,
        k: int = 5,
        document_ids: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Perform hybrid retrieval combining dense and sparse search.

        Args:
            query: User's research question.
            k: Number of final results to return.
            document_ids: Optional filter to specific documents.

        Returns:
            Ranked list of dicts: {'text', 'metadata', 'rrf_score', 'dense_rank', 'sparse_rank'}
        """
        # Fetch more candidates than needed for better fusion
        fetch_k = k * 3

        # ── Dense Retrieval (Vector Similarity) ──────────────────
        query_embedding = generate_query_embedding(query)
        dense_results = vector_store.similarity_search(
            query_embedding=query_embedding,
            k=fetch_k,
            document_ids=document_ids,
        )

        # ── Sparse Retrieval (BM25) ─────────────────────────────
        sparse_results = bm25_retriever.search(
            query=query,
            k=fetch_k,
            document_ids=document_ids,
        )

        # ── Reciprocal Rank Fusion ───────────────────────────────
        fused_results = self._reciprocal_rank_fusion(
            dense_results=dense_results,
            sparse_results=sparse_results,
        )

        # Sort by fused score and take top k
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        top_results = fused_results[:k]

        logger.info(
            f"Hybrid retrieval: {len(dense_results)} dense + "
            f"{len(sparse_results)} sparse → {len(top_results)} fused results."
        )

        return top_results

    def _reciprocal_rank_fusion(
        self,
        dense_results: list[dict],
        sparse_results: list[dict],
    ) -> list[dict]:
        """
        Apply Reciprocal Rank Fusion (RRF) to combine two ranked lists.

        RRF Score = Σ (weight / (k + rank))

        where k is a smoothing constant (default 60) and rank is 1-indexed.
        """
        # Build a unified doc map using text content as key
        doc_map: dict[str, dict] = {}

        # Process dense results
        for rank, result in enumerate(dense_results, start=1):
            text_key = result["text"]
            if text_key not in doc_map:
                doc_map[text_key] = {
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": result.get("score", 0.0),
                    "sparse_score": 0.0,
                }
            doc_map[text_key]["dense_rank"] = rank
            doc_map[text_key]["rrf_score"] += self.dense_weight / (self.rrf_k + rank)

        # Process sparse results
        for rank, result in enumerate(sparse_results, start=1):
            text_key = result["text"]
            if text_key not in doc_map:
                doc_map[text_key] = {
                    "text": result["text"],
                    "metadata": result["metadata"],
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": 0.0,
                    "sparse_score": result.get("score", 0.0),
                }
            doc_map[text_key]["sparse_rank"] = rank
            doc_map[text_key]["sparse_score"] = result.get("score", 0.0)
            doc_map[text_key]["rrf_score"] += self.sparse_weight / (self.rrf_k + rank)

        return list(doc_map.values())


# Global instance
hybrid_retriever = HybridRetriever()
