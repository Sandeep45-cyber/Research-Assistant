"""
S3 Service — upload, download, and manage files in AWS S3.
"""
import boto3
from botocore.exceptions import ClientError
from app.config import settings
import logging

logger = logging.getLogger(__name__)


class S3Service:
    """Manages raw file storage in AWS S3."""

    def __init__(self):
        self.client = boto3.client(
            "s3",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.bucket_name = settings.s3_bucket_name

    def create_bucket_if_not_exists(self):
        """Ensure the S3 bucket exists, create it if not."""
        try:
            self.client.head_bucket(Bucket=self.bucket_name)
            logger.info(f"S3 bucket '{self.bucket_name}' already exists.")
        except ClientError as e:
            error_code = int(e.response["Error"]["Code"])
            if error_code == 404:
                try:
                    if settings.aws_region == "us-east-1":
                        self.client.create_bucket(Bucket=self.bucket_name)
                    else:
                        self.client.create_bucket(
                            Bucket=self.bucket_name,
                            CreateBucketConfiguration={
                                "LocationConstraint": settings.aws_region
                            },
                        )
                    logger.info(f"Created S3 bucket '{self.bucket_name}'.")
                except ClientError as create_err:
                    logger.error(f"Failed to create S3 bucket: {create_err}")
                    raise
            else:
                logger.error(f"Error checking S3 bucket: {e}")
                raise

    def upload_file(self, file_bytes: bytes, filename: str, document_id: str) -> str:
        """
        Upload a raw file to S3.

        Args:
            file_bytes: Raw file content.
            filename: Original filename.
            document_id: Unique document identifier.

        Returns:
            S3 object key.
        """
        s3_key = f"documents/{document_id}/{filename}"
        try:
            self.client.put_object(
                Bucket=self.bucket_name,
                Key=s3_key,
                Body=file_bytes,
                Metadata={
                    "document_id": document_id,
                    "original_filename": filename,
                },
            )
            logger.info(f"Uploaded file to S3: {s3_key}")
            return s3_key
        except ClientError as e:
            logger.error(f"Failed to upload to S3: {e}")
            raise

    def download_file(self, document_id: str, filename: str) -> bytes:
        """
        Download a file from S3.

        Args:
            document_id: Unique document identifier.
            filename: Original filename.

        Returns:
            Raw file bytes.
        """
        s3_key = f"documents/{document_id}/{filename}"
        try:
            response = self.client.get_object(
                Bucket=self.bucket_name, Key=s3_key
            )
            return response["Body"].read()
        except ClientError as e:
            logger.error(f"Failed to download from S3: {e}")
            raise

    def delete_file(self, document_id: str, filename: str):
        """Delete a file from S3."""
        s3_key = f"documents/{document_id}/{filename}"
        try:
            self.client.delete_object(Bucket=self.bucket_name, Key=s3_key)
            logger.info(f"Deleted file from S3: {s3_key}")
        except ClientError as e:
            logger.error(f"Failed to delete from S3: {e}")
            raise


# Global instance
s3_service = S3Service()
