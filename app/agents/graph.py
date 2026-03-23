"""
LangGraph — compiles the research agent workflow graph.

Flow:
    START → research_agent → verification_agent →
        [PASS] → finalize → END
        [NEEDS_REVISION & count < max] → self_correction → research_agent (loop)
        [NEEDS_REVISION & count >= max] → finalize → END
"""
import logging
from langgraph.graph import StateGraph, END
from app.agents.state import ResearchState
from app.agents.research_agent import research_agent
from app.agents.verification_agent import verification_agent
from app.agents.self_correction import self_correction
from app.config import settings

logger = logging.getLogger(__name__)


def finalize(state: ResearchState) -> dict:
    """
    Finalize node — sets the final answer from the research answer.
    Called when verification passes or max revisions reached.
    """
    final_answer = state.get("research_answer", "Unable to generate an answer.")
    verification_result = state.get("verification_result", "UNKNOWN")
    revision_count = state.get("revision_count", 0)

    if verification_result == "NEEDS_REVISION" and revision_count >= state.get("max_revisions", 3):
        # Max revisions reached — add disclaimer
        final_answer = (
            f"{final_answer}\n\n"
            f"---\n"
            f"⚠️ **Note**: This answer reached the maximum revision limit ({revision_count} revisions). "
            f"Some verification concerns may remain. Please review critically."
        )

    logger.info(
        f"Finalized answer: verification={verification_result}, "
        f"revisions={revision_count}."
    )

    return {
        "final_answer": final_answer,
    }


def should_revise(state: ResearchState) -> str:
    """
    Conditional edge: decide whether to revise or finalize.

    Returns:
        'self_correction' if revision needed and under limit.
        'finalize' if passed or max revisions reached.
    """
    verification_result = state.get("verification_result", "PASS")
    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", settings.max_revisions)

    if verification_result == "NEEDS_REVISION" and revision_count < max_revisions:
        logger.info(
            f"Routing to self-correction (revision {revision_count + 1}/{max_revisions})."
        )
        return "self_correction"
    else:
        logger.info(f"Routing to finalize (result={verification_result}).")
        return "finalize"


def build_research_graph() -> StateGraph:
    """Build and compile the LangGraph research workflow."""

    workflow = StateGraph(ResearchState)

    # ── Add Nodes ────────────────────────────────────────────────
    workflow.add_node("research_agent", research_agent)
    workflow.add_node("verification_agent", verification_agent)
    workflow.add_node("self_correction", self_correction)
    workflow.add_node("finalize", finalize)

    # ── Add Edges ────────────────────────────────────────────────
    workflow.set_entry_point("research_agent")

    workflow.add_edge("research_agent", "verification_agent")

    workflow.add_conditional_edges(
        "verification_agent",
        should_revise,
        {
            "self_correction": "self_correction",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("self_correction", "research_agent")  # Loop back
    workflow.add_edge("finalize", END)

    logger.info("Research graph compiled successfully.")
    return workflow.compile()


# Compile the graph
research_graph = build_research_graph()


async def run_research(query: str, document_ids: list[str] = None) -> dict:
    """
    Execute the full research pipeline.

    Args:
        query: User's research question.
        document_ids: Optional filter to specific documents.

    Returns:
        Dict with final_answer, sources, verification_status, revision_count, etc.
    """
    initial_state: ResearchState = {
        "query": query,
        "document_ids": document_ids,
        "retrieved_docs": [],
        "retrieved_context": "",
        "research_answer": "",
        "verification_result": "",
        "verification_feedback": "",
        "revision_count": 0,
        "max_revisions": settings.max_revisions,
        "final_answer": "",
        "sources": [],
    }

    logger.info(f"Starting research pipeline for query: '{query[:100]}...'")

    # Run the graph
    result = research_graph.invoke(initial_state)

    logger.info(
        f"Research pipeline complete: "
        f"verification={result.get('verification_result')}, "
        f"revisions={result.get('revision_count')}."
    )

    return {
        "query": query,
        "answer": result.get("final_answer", ""),
        "sources": result.get("sources", []),
        "verification_status": result.get("verification_result", "UNKNOWN"),
        "verification_feedback": result.get("verification_feedback", ""),
        "revision_count": result.get("revision_count", 0),
        "retrieved_chunks": len(result.get("retrieved_docs", [])),
    }
