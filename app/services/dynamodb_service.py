"""
DynamoDB Service — document metadata and processing state management.
"""
import boto3
from botocore.exceptions import ClientError
from datetime import datetime, timezone
from typing import Optional
from app.config import settings
from app.models import ProcessingStatus
import logging

logger = logging.getLogger(__name__)


class DynamoDBService:
    """Manages document metadata and processing state in DynamoDB."""

    def __init__(self):
        self.client = boto3.client(
            "dynamodb",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.resource = boto3.resource(
            "dynamodb",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.table_name = settings.dynamodb_table_name
        self._table = None

    @property
    def table(self):
        if self._table is None:
            self._table = self.resource.Table(self.table_name)
        return self._table

    def create_table_if_not_exists(self):
        """Create the DynamoDB table if it doesn't exist."""
        try:
            self.client.describe_table(TableName=self.table_name)
            logger.info(f"DynamoDB table '{self.table_name}' already exists.")
        except self.client.exceptions.ResourceNotFoundException:
            try:
                self.client.create_table(
                    TableName=self.table_name,
                    KeySchema=[
                        {"AttributeName": "document_id", "KeyType": "HASH"},
                    ],
                    AttributeDefinitions=[
                        {"AttributeName": "document_id", "AttributeType": "S"},
                    ],
                    BillingMode="PAY_PER_REQUEST",
                )
                # Wait until the table is created
                waiter = self.client.get_waiter("table_exists")
                waiter.wait(TableName=self.table_name)
                logger.info(f"Created DynamoDB table '{self.table_name}'.")
            except ClientError as e:
                logger.error(f"Failed to create DynamoDB table: {e}")
                raise

    def save_document_metadata(
        self,
        document_id: str,
        filename: str,
        s3_key: str,
        file_size: int,
        status: ProcessingStatus = ProcessingStatus.UPLOADED,
    ) -> dict:
        """
        Save document metadata to DynamoDB.

        Args:
            document_id: Unique document identifier.
            filename: Original filename.
            s3_key: S3 storage key.
            file_size: File size in bytes.
            status: Initial processing status.

        Returns:
            Saved item dict.
        """
        item = {
            "document_id": document_id,
            "filename": filename,
            "upload_time": datetime.now(timezone.utc).isoformat(),
            "status": status.value,
            "s3_key": s3_key,
            "file_size": file_size,
            "chunk_count": 0,
            "error_message": "",
        }
        try:
            self.table.put_item(Item=item)
            logger.info(f"Saved metadata for document '{document_id}'.")
            return item
        except ClientError as e:
            logger.error(f"Failed to save metadata: {e}")
            raise

    def update_processing_status(
        self,
        document_id: str,
        status: ProcessingStatus,
        chunk_count: Optional[int] = None,
        error_message: Optional[str] = None,
    ):
        """
        Update the processing status of a document.

        State machine: UPLOADED → EXTRACTING → CHUNKING → EMBEDDING → READY
                       Any state → ERROR (on failure)
        """
        update_expr = "SET #st = :status, updated_at = :updated_at"
        expr_values = {
            ":status": status.value,
            ":updated_at": datetime.now(timezone.utc).isoformat(),
        }
        expr_names = {"#st": "status"}

        if chunk_count is not None:
            update_expr += ", chunk_count = :chunk_count"
            expr_values[":chunk_count"] = chunk_count

        if error_message is not None:
            update_expr += ", error_message = :error_message"
            expr_values[":error_message"] = error_message

        try:
            self.table.update_item(
                Key={"document_id": document_id},
                UpdateExpression=update_expr,
                ExpressionAttributeNames=expr_names,
                ExpressionAttributeValues=expr_values,
            )
            logger.info(
                f"Updated document '{document_id}' status to '{status.value}'."
            )
        except ClientError as e:
            logger.error(f"Failed to update status: {e}")
            raise

    def get_document(self, document_id: str) -> Optional[dict]:
        """Get metadata for a specific document."""
        try:
            response = self.table.get_item(Key={"document_id": document_id})
            return response.get("Item")
        except ClientError as e:
            logger.error(f"Failed to get document: {e}")
            raise

    def list_documents(self) -> list[dict]:
        """List all documents with their metadata."""
        try:
            response = self.table.scan()
            items = response.get("Items", [])
            # Handle pagination
            while "LastEvaluatedKey" in response:
                response = self.table.scan(
                    ExclusiveStartKey=response["LastEvaluatedKey"]
                )
                items.extend(response.get("Items", []))
            return items
        except ClientError as e:
            logger.error(f"Failed to list documents: {e}")
            raise

    def delete_document(self, document_id: str):
        """Delete document metadata from DynamoDB."""
        try:
            self.table.delete_item(Key={"document_id": document_id})
            logger.info(f"Deleted metadata for document '{document_id}'.")
        except ClientError as e:
            logger.error(f"Failed to delete document: {e}")
            raise


# Global instance
dynamodb_service = DynamoDBService()
