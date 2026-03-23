"""
CloudWatch Service — structured logging, metrics, and monitoring.
"""
import boto3
import json
import logging
import time
from datetime import datetime, timezone
from botocore.exceptions import ClientError
from app.config import settings

logger = logging.getLogger(__name__)


class CloudWatchService:
    """Manages structured logging and custom metrics via AWS CloudWatch."""

    def __init__(self):
        self.logs_client = boto3.client(
            "logs",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.cloudwatch_client = boto3.client(
            "cloudwatch",
            aws_access_key_id=settings.aws_access_key_id,
            aws_secret_access_key=settings.aws_secret_access_key,
            region_name=settings.aws_region,
        )
        self.log_group = settings.cloudwatch_log_group
        self.log_stream = settings.cloudwatch_log_stream
        self._sequence_token = None
        self._initialized = False

    def initialize(self):
        """Create log group and stream if they don't exist."""
        if self._initialized:
            return

        # Create log group
        try:
            self.logs_client.create_log_group(logGroupName=self.log_group)
            logger.info(f"Created CloudWatch log group: {self.log_group}")
        except self.logs_client.exceptions.ResourceAlreadyExistsException:
            logger.info(f"CloudWatch log group already exists: {self.log_group}")
        except ClientError as e:
            logger.error(f"Failed to create CloudWatch log group: {e}")
            raise

        # Create log stream
        try:
            self.logs_client.create_log_stream(
                logGroupName=self.log_group,
                logStreamName=self.log_stream,
            )
            logger.info(f"Created CloudWatch log stream: {self.log_stream}")
        except self.logs_client.exceptions.ResourceAlreadyExistsException:
            logger.info(f"CloudWatch log stream already exists: {self.log_stream}")
        except ClientError as e:
            logger.error(f"Failed to create CloudWatch log stream: {e}")
            raise

        self._initialized = True

    def log_event(self, level: str, message: str, metadata: dict = None):
        """
        Send a structured log event to CloudWatch.

        Args:
            level: Log level (INFO, WARNING, ERROR, etc.)
            message: Log message.
            metadata: Additional structured data.
        """
        self.initialize()

        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "message": message,
            "metadata": metadata or {},
        }

        try:
            kwargs = {
                "logGroupName": self.log_group,
                "logStreamName": self.log_stream,
                "logEvents": [
                    {
                        "timestamp": int(time.time() * 1000),
                        "message": json.dumps(log_entry),
                    }
                ],
            }

            if self._sequence_token:
                kwargs["sequenceToken"] = self._sequence_token

            response = self.logs_client.put_log_events(**kwargs)
            self._sequence_token = response.get("nextSequenceToken")

        except self.logs_client.exceptions.InvalidSequenceTokenException as e:
            # Retrieve correct sequence token and retry
            self._sequence_token = e.response["Error"]["Message"].split(": ")[-1]
            if self._sequence_token == "null":
                self._sequence_token = None
            self.log_event(level, message, metadata)  # Retry once

        except ClientError as e:
            logger.error(f"Failed to send CloudWatch log: {e}")

    def put_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "Count",
        dimensions: list[dict] = None,
    ):
        """
        Publish a custom metric to CloudWatch.

        Args:
            metric_name: Name of the metric (e.g., 'DocumentProcessingTime').
            value: Metric value.
            unit: AWS metric unit (Seconds, Count, Bytes, etc.).
            dimensions: Optional metric dimensions.
        """
        try:
            metric_data = {
                "MetricName": metric_name,
                "Value": value,
                "Unit": unit,
                "Timestamp": datetime.now(timezone.utc),
            }
            if dimensions:
                metric_data["Dimensions"] = dimensions

            self.cloudwatch_client.put_metric_data(
                Namespace="RAGApp/ResearchAssistant",
                MetricData=[metric_data],
            )
        except ClientError as e:
            logger.error(f"Failed to put CloudWatch metric: {e}")

    # ── Convenience methods ───────────────────────────────────────

    def log_document_upload(self, document_id: str, filename: str, file_size: int):
        """Log a document upload event."""
        self.log_event(
            "INFO",
            f"Document uploaded: {filename}",
            {"document_id": document_id, "filename": filename, "file_size": file_size},
        )
        self.put_metric("DocumentUploads", 1)
        self.put_metric("UploadFileSize", file_size, unit="Bytes")

    def log_processing_complete(self, document_id: str, duration_seconds: float, chunk_count: int):
        """Log document processing completion."""
        self.log_event(
            "INFO",
            f"Document processing complete: {document_id}",
            {
                "document_id": document_id,
                "duration_seconds": duration_seconds,
                "chunk_count": chunk_count,
            },
        )
        self.put_metric("ProcessingDuration", duration_seconds, unit="Seconds")
        self.put_metric("ChunksGenerated", chunk_count)

    def log_query(self, query: str, duration_seconds: float, revision_count: int, status: str):
        """Log a research query and its outcome."""
        self.log_event(
            "INFO",
            f"Research query completed",
            {
                "query": query[:200],
                "duration_seconds": duration_seconds,
                "revision_count": revision_count,
                "verification_status": status,
            },
        )
        self.put_metric("QueryLatency", duration_seconds, unit="Seconds")
        self.put_metric("QueryCount", 1)
        self.put_metric("SelfCorrectionRevisions", revision_count)

    def log_error(self, operation: str, error_message: str, metadata: dict = None):
        """Log an error event."""
        self.log_event(
            "ERROR",
            f"Error in {operation}: {error_message}",
            {"operation": operation, "error": error_message, **(metadata or {})},
        )
        self.put_metric("Errors", 1)


# Global instance
cloudwatch_service = CloudWatchService()
