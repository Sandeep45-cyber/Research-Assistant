"""
FastAPI application — entry point for the Research Assistant API.
"""
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.models import HealthResponse
from app.services.s3_service import s3_service
from app.services.dynamodb_service import dynamodb_service
from app.services.cloudwatch_service import cloudwatch_service
from app.routes import upload, query, documents

# ── Logging Setup ────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Lifespan — initialize AWS resources on startup ───────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize AWS resources on startup."""
    logger.info("=" * 60)
    logger.info("🚀 Research Assistant API starting up...")
    logger.info("=" * 60)

    # Initialize AWS resources
    init_errors = []

    try:
        s3_service.create_bucket_if_not_exists()
        logger.info("✅ S3 bucket ready.")
    except Exception as e:
        logger.error(f"❌ S3 initialization failed: {e}")
        init_errors.append(f"S3: {e}")

    try:
        dynamodb_service.create_table_if_not_exists()
        logger.info("✅ DynamoDB table ready.")
    except Exception as e:
        logger.error(f"❌ DynamoDB initialization failed: {e}")
        init_errors.append(f"DynamoDB: {e}")

    try:
        cloudwatch_service.initialize()
        logger.info("✅ CloudWatch logging ready.")
    except Exception as e:
        logger.error(f"❌ CloudWatch initialization failed: {e}")
        init_errors.append(f"CloudWatch: {e}")

    if init_errors:
        logger.warning(
            f"⚠️ Some AWS services failed to initialize: {init_errors}. "
            f"The app will still run, but some features may not work."
        )

    cloudwatch_service.log_event("INFO", "Application started", {
        "region": settings.aws_region,
        "bucket": settings.s3_bucket_name,
        "table": settings.dynamodb_table_name,
    })

    logger.info("🔬 Research Assistant API is ready!")
    logger.info(f"   Model: {settings.groq_model_name}")
    logger.info(f"   Embedding: {settings.embedding_model_name}")
    logger.info(f"   Max Revisions: {settings.max_revisions}")
    logger.info("=" * 60)

    yield

    logger.info("Research Assistant API shutting down.")
    cloudwatch_service.log_event("INFO", "Application shutting down")


# ── FastAPI App ──────────────────────────────────────────────────
app = FastAPI(
    title="Research Assistant API",
    description=(
        "LangGraph-powered research assistant with hybrid retrieval, "
        "verification agent, and self-correction mechanism. "
        "Integrated with AWS (S3, DynamoDB, CloudWatch)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register Routers ────────────────────────────────────────────
app.include_router(upload.router)
app.include_router(query.router)
app.include_router(documents.router)


# ── Health Check ─────────────────────────────────────────────────
@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Check API and service health."""
    services = {}

    # Check S3
    try:
        s3_service.client.head_bucket(Bucket=settings.s3_bucket_name)
        services["s3"] = "healthy"
    except Exception:
        services["s3"] = "unhealthy"

    # Check DynamoDB
    try:
        dynamodb_service.client.describe_table(TableName=settings.dynamodb_table_name)
        services["dynamodb"] = "healthy"
    except Exception:
        services["dynamodb"] = "unhealthy"

    # Check CloudWatch
    try:
        cloudwatch_service.logs_client.describe_log_groups(
            logGroupNamePrefix=settings.cloudwatch_log_group, limit=1
        )
        services["cloudwatch"] = "healthy"
    except Exception:
        services["cloudwatch"] = "unhealthy"

    # Check Groq API key
    services["groq"] = "configured" if settings.groq_api_key else "not_configured"

    overall = "healthy" if all(
        v in ("healthy", "configured") for v in services.values()
    ) else "degraded"

    return HealthResponse(
        status=overall,
        timestamp=datetime.now(timezone.utc).isoformat(),
        services=services,
    )
