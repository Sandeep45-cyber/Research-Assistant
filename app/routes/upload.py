"""
Upload route — handles file upload, S3 storage, and background processing.
"""
import uuid
import time
import logging
from fastapi import APIRouter, UploadFile, File, BackgroundTasks, HTTPException

from app.models import UploadResponse, ProcessingStatus
from app.services.s3_service import s3_service
from app.services.dynamodb_service import dynamodb_service
from app.services.cloudwatch_service import cloudwatch_service
from app.processing.text_extractor import extract_text
from app.processing.chunker import chunk_text
from app.processing.embedder import generate_embeddings
from app.retrieval.vector_store import vector_store
from app.retrieval.bm25_retriever import bm25_retriever

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["upload"])

ALLOWED_EXTENSIONS = {"pdf", "docx", "txt"}


def _get_extension(filename: str) -> str:
    return filename.lower().rsplit(".", 1)[-1] if "." in filename else ""


async def process_document(document_id: str, file_bytes: bytes, filename: str):
    """
    Background task: extract text → chunk → embed → store in vector DB.
    Updates DynamoDB processing state at each stage.
    """
    start_time = time.time()

    try:
        # ── Stage 1: Extract Text ────────────────────────────────
        dynamodb_service.update_processing_status(document_id, ProcessingStatus.EXTRACTING)
        text = extract_text(file_bytes, filename)

        if not text.strip():
            raise ValueError("No text could be extracted from the file.")

        # ── Stage 2: Chunk Text ──────────────────────────────────
        dynamodb_service.update_processing_status(document_id, ProcessingStatus.CHUNKING)
        chunks = chunk_text(text, document_id, filename)

        if not chunks:
            raise ValueError("No chunks were generated from the text.")

        # ── Stage 3: Generate Embeddings ─────────────────────────
        dynamodb_service.update_processing_status(document_id, ProcessingStatus.EMBEDDING)
        embeddings = generate_embeddings(chunks)

        # ── Stage 4: Store in Vector DB + BM25 Index ─────────────
        vector_store.add_documents(document_id, chunks, embeddings)
        bm25_retriever.add_documents(document_id, chunks)

        # ── Stage 5: Mark as READY ──────────────────────────────
        dynamodb_service.update_processing_status(
            document_id,
            ProcessingStatus.READY,
            chunk_count=len(chunks),
        )

        duration = time.time() - start_time
        cloudwatch_service.log_processing_complete(document_id, duration, len(chunks))

        logger.info(
            f"Document '{document_id}' processed successfully: "
            f"{len(chunks)} chunks in {duration:.2f}s."
        )

    except Exception as e:
        error_msg = str(e)
        dynamodb_service.update_processing_status(
            document_id,
            ProcessingStatus.ERROR,
            error_message=error_msg,
        )
        cloudwatch_service.log_error("document_processing", error_msg, {"document_id": document_id})
        logger.error(f"Document processing failed for '{document_id}': {error_msg}")


@router.post("/upload", response_model=UploadResponse)
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
):
    """
    Upload a document file for processing.

    Flow: Upload → S3 → DynamoDB metadata → Background processing
          (extract → chunk → embed → vector store)
    """
    # Validate file extension
    extension = _get_extension(file.filename)
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{extension}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    # Read file content
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    # Generate unique document ID
    document_id = str(uuid.uuid4())

    # ── Step 1: Upload to S3 ─────────────────────────────────────
    try:
        s3_key = s3_service.upload_file(file_bytes, file.filename, document_id)
    except Exception as e:
        cloudwatch_service.log_error("s3_upload", str(e))
        raise HTTPException(status_code=500, detail=f"Failed to upload to S3: {str(e)}")

    # ── Step 2: Save metadata to DynamoDB ────────────────────────
    try:
        dynamodb_service.save_document_metadata(
            document_id=document_id,
            filename=file.filename,
            s3_key=s3_key,
            file_size=len(file_bytes),
        )
    except Exception as e:
        cloudwatch_service.log_error("dynamodb_save", str(e))
        raise HTTPException(status_code=500, detail=f"Failed to save metadata: {str(e)}")

    # ── Step 3: Log upload event ─────────────────────────────────
    cloudwatch_service.log_document_upload(document_id, file.filename, len(file_bytes))

    # ── Step 4: Start background processing ──────────────────────
    background_tasks.add_task(process_document, document_id, file_bytes, file.filename)

    return UploadResponse(
        document_id=document_id,
        filename=file.filename,
        status=ProcessingStatus.UPLOADED,
        message="File uploaded successfully. Processing started in background.",
        s3_key=s3_key,
    )
