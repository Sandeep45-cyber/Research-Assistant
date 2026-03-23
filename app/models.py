"""
Pydantic models for request/response schemas.
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum


class ProcessingStatus(str, Enum):
    """Document processing state machine."""
    UPLOADED = "UPLOADED"
    EXTRACTING = "EXTRACTING"
    CHUNKING = "CHUNKING"
    EMBEDDING = "EMBEDDING"
    READY = "READY"
    ERROR = "ERROR"


# ─── Request Models ───────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Research query request."""
    query: str = Field(..., min_length=1, description="Research question")
    document_ids: Optional[list[str]] = Field(
        default=None,
        description="Filter retrieval to specific documents. None = search all."
    )


# ─── Response Models ──────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Response after file upload."""
    document_id: str
    filename: str
    status: ProcessingStatus
    message: str
    s3_key: str


class DocumentMetadata(BaseModel):
    """Document metadata from DynamoDB."""
    document_id: str
    filename: str
    upload_time: str
    status: ProcessingStatus
    s3_key: str
    chunk_count: int = 0
    file_size: int = 0
    error_message: Optional[str] = None


class QueryResponse(BaseModel):
    """Research query response."""
    query: str
    answer: str
    sources: list[str]
    verification_status: str
    verification_feedback: str
    revision_count: int
    retrieved_chunks: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    timestamp: str
    services: dict
