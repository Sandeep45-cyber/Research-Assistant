"""
Documents route — list, get, and delete documents.
"""
import logging
from fastapi import APIRouter, HTTPException
from app.models import DocumentMetadata, ProcessingStatus
from app.services.dynamodb_service import dynamodb_service
from app.services.s3_service import s3_service
from app.services.cloudwatch_service import cloudwatch_service
from app.retrieval.vector_store import vector_store
from app.retrieval.bm25_retriever import bm25_retriever

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["documents"])


@router.get("/documents", response_model=list[DocumentMetadata])
async def list_documents():
    """List all uploaded documents with their processing status."""
    try:
        items = dynamodb_service.list_documents()
        documents = []
        for item in items:
            documents.append(
                DocumentMetadata(
                    document_id=item["document_id"],
                    filename=item["filename"],
                    upload_time=item["upload_time"],
                    status=ProcessingStatus(item["status"]),
                    s3_key=item["s3_key"],
                    chunk_count=int(item.get("chunk_count", 0)),
                    file_size=int(item.get("file_size", 0)),
                    error_message=item.get("error_message") or None,
                )
            )
        # Sort by upload time descending
        documents.sort(key=lambda d: d.upload_time, reverse=True)
        return documents
    except Exception as e:
        logger.error(f"Failed to list documents: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {str(e)}")


@router.get("/documents/{document_id}", response_model=DocumentMetadata)
async def get_document(document_id: str):
    """Get metadata and processing status for a specific document."""
    try:
        item = dynamodb_service.get_document(document_id)
        if not item:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")
        return DocumentMetadata(
            document_id=item["document_id"],
            filename=item["filename"],
            upload_time=item["upload_time"],
            status=ProcessingStatus(item["status"]),
            s3_key=item["s3_key"],
            chunk_count=int(item.get("chunk_count", 0)),
            file_size=int(item.get("file_size", 0)),
            error_message=item.get("error_message") or None,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get document: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get document: {str(e)}")


@router.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """
    Delete a document from all stores (S3, DynamoDB, ChromaDB, BM25).
    """
    try:
        # Get document info first
        item = dynamodb_service.get_document(document_id)
        if not item:
            raise HTTPException(status_code=404, detail=f"Document '{document_id}' not found.")

        filename = item["filename"]

        # Delete from all stores
        try:
            s3_service.delete_file(document_id, filename)
        except Exception as e:
            logger.warning(f"Failed to delete from S3: {e}")

        try:
            vector_store.delete_document(document_id)
        except Exception as e:
            logger.warning(f"Failed to delete from vector store: {e}")

        try:
            bm25_retriever.delete_document(document_id)
        except Exception as e:
            logger.warning(f"Failed to delete from BM25 index: {e}")

        dynamodb_service.delete_document(document_id)

        cloudwatch_service.log_event(
            "INFO",
            f"Document deleted: {document_id}",
            {"document_id": document_id, "filename": filename},
        )

        return {"message": f"Document '{document_id}' deleted successfully."}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to delete document: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to delete document: {str(e)}")
