"""
Query route — handles research queries through the LangGraph pipeline.
"""
import time
import logging
from fastapi import APIRouter, HTTPException

from app.models import QueryRequest, QueryResponse
from app.agents.graph import run_research
from app.services.cloudwatch_service import cloudwatch_service
from app.retrieval.vector_store import vector_store

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def research_query(request: QueryRequest):
    """
    Send a research question through the LangGraph agent pipeline.

    Flow: Query → Hybrid Retrieval → Research Agent → Verification Agent →
          (Self-Correction loop if needed) → Final Answer
    """
    # Check if there are any documents in the store
    doc_count = vector_store.get_document_count()
    if doc_count == 0:
        raise HTTPException(
            status_code=400,
            detail="No documents have been uploaded yet. Please upload documents first.",
        )

    start_time = time.time()

    try:
        result = await run_research(
            query=request.query,
            document_ids=request.document_ids,
        )

        duration = time.time() - start_time

        # Log query metrics to CloudWatch
        cloudwatch_service.log_query(
            query=request.query,
            duration_seconds=duration,
            revision_count=result.get("revision_count", 0),
            status=result.get("verification_status", "UNKNOWN"),
        )

        return QueryResponse(
            query=result["query"],
            answer=result["answer"],
            sources=result.get("sources", []),
            verification_status=result.get("verification_status", "UNKNOWN"),
            verification_feedback=result.get("verification_feedback", ""),
            revision_count=result.get("revision_count", 0),
            retrieved_chunks=result.get("retrieved_chunks", 0),
        )

    except Exception as e:
        duration = time.time() - start_time
        cloudwatch_service.log_error(
            "research_query",
            str(e),
            {"query": request.query[:200], "duration": duration},
        )
        logger.error(f"Research query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Research query failed: {str(e)}")
