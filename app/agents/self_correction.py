"""
Self-Correction Node — triggers revision of the research answer based on verification feedback.
"""
import logging
from app.agents.state import ResearchState

logger = logging.getLogger(__name__)


def self_correction(state: ResearchState) -> dict:
    """
    Self-Correction node — prepares state for re-running the research agent
    with verification feedback for revision.

    This node simply increments the revision counter. The actual revision
    happens when the research_agent node runs again with the feedback in state.
    """
    revision_count = state.get("revision_count", 0) + 1

    logger.info(
        f"Self-correction triggered (revision #{revision_count}). "
        f"Feedback: {state.get('verification_feedback', '')[:200]}..."
    )

    return {
        "revision_count": revision_count,
    }
