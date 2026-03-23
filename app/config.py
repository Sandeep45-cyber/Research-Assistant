"""
Application configuration loaded from environment variables.
"""
import os
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # AWS
    aws_access_key_id: str = os.getenv("AWS_ACCESS_KEY_ID", "")
    aws_secret_access_key: str = os.getenv("AWS_SECRET_ACCESS_KEY", "")
    aws_region: str = os.getenv("AWS_REGION", "us-east-1")

    # S3
    s3_bucket_name: str = os.getenv("S3_BUCKET_NAME", "ragapp-research-assistant")

    # DynamoDB
    dynamodb_table_name: str = os.getenv("DYNAMODB_TABLE_NAME", "ragapp-documents")

    # CloudWatch
    cloudwatch_log_group: str = os.getenv("CLOUDWATCH_LOG_GROUP", "ragapp-research-assistant")
    cloudwatch_log_stream: str = os.getenv("CLOUDWATCH_LOG_STREAM", "api-logs")

    # Groq LLM
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model_name: str = os.getenv("GROQ_MODEL_NAME", "llama-3.3-70b-versatile")

    # Embedding
    embedding_model_name: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")

    # ChromaDB
    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")

    # App settings
    max_revisions: int = int(os.getenv("MAX_REVISIONS", "3"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "5"))

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
