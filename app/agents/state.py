"""
LangGraph State — defines the shared state for the research agent workflow.
"""
from typing import TypedDict, Optional, Annotated
from operator import add


class ResearchState(TypedDict):
    """
    Shared state passed through the LangGraph research pipeline.

    Flow: Research Agent → Verification Agent → (Self-Correction → Research Agent) → Done
    """

    # Input
    query: str                              # User's research question
    document_ids: Optional[list[str]]       # Optional document filter

    # Retrieval
    retrieved_docs: list[dict]              # Hybrid retrieval results
    retrieved_context: str                  # Formatted context string for LLM

    # Research Agent Output
    research_answer: str                    # Generated answer from research agent

    # Verification Agent Output
    verification_result: str               # "PASS" | "NEEDS_REVISION"
    verification_feedback: str             # Detailed feedback on issues found

    # Self-Correction tracking
    revision_count: int                     # Current revision iteration
    max_revisions: int                      # Maximum allowed revisions (default: 3)

    # Final Output
    final_answer: str                       # Accepted final response
    sources: list[str]                      # Source citations (filename + chunk_index)
