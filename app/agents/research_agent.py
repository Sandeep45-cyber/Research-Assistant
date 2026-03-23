"""
Research Agent — performs hybrid retrieval and generates research answers via Groq.
"""
import logging
from langchain_groq import ChatGroq
from app.config import settings
from app.agents.state import ResearchState
from app.retrieval.hybrid_retriever import hybrid_retriever

logger = logging.getLogger(__name__)

# Initialize Groq LLM
llm = ChatGroq(
    api_key=settings.groq_api_key,
    model_name=settings.groq_model_name,
    temperature=0.1,
    max_tokens=4096,
)

RESEARCH_PROMPT = """You are an expert research assistant. Your task is to provide a comprehensive, 
accurate, and well-structured answer to the user's question based ONLY on the provided context.

## Rules:
1. ONLY use information from the provided context to answer the question.
2. If the context doesn't contain enough information, clearly state what is missing.
3. Cite your sources by referencing the document name and chunk number.
4. Structure your answer with clear sections if the topic is complex.
5. Be precise and avoid speculation beyond what the sources support.

## Context (Retrieved Documents):
{context}

## User Question:
{query}

## Previous Feedback (if revising):
{feedback}

## Your Research Answer:
"""

RESEARCH_REVISION_PROMPT = """You are an expert research assistant revising a previous answer based on 
verification feedback. Your goal is to fix the specific issues identified.

## Original Answer:
{previous_answer}

## Verification Feedback (Issues to Fix):
{feedback}

## Context (Retrieved Documents):
{context}

## User Question:
{query}

## Revised Answer (fix ALL identified issues):
"""


def research_agent(state: ResearchState) -> dict:
    """
    Research Agent node — retrieves relevant documents and generates an answer.

    If this is a revision (revision_count > 0), uses the revision prompt instead.
    """
    query = state["query"]
    revision_count = state.get("revision_count", 0)
    feedback = state.get("verification_feedback", "")
    document_ids = state.get("document_ids")

    logger.info(
        f"Research agent invoked (revision #{revision_count}): '{query[:100]}...'"
    )

    # ── Step 1: Hybrid Retrieval ─────────────────────────────────
    retrieved_docs = hybrid_retriever.retrieve(
        query=query,
        k=settings.retrieval_top_k,
        document_ids=document_ids,
    )

    # Format context for the LLM
    context_parts = []
    sources = []
    for i, doc in enumerate(retrieved_docs, 1):
        meta = doc.get("metadata", {})
        source_ref = f"{meta.get('filename', 'unknown')} (chunk {meta.get('chunk_index', '?')})"
        context_parts.append(
            f"[Source {i}: {source_ref}]\n{doc['text']}"
        )
        sources.append(source_ref)

    context = "\n\n---\n\n".join(context_parts) if context_parts else "No relevant documents found."

    # ── Step 2: Generate Answer via Groq ─────────────────────────
    if revision_count > 0 and feedback:
        # Revision mode
        prompt = RESEARCH_REVISION_PROMPT.format(
            previous_answer=state.get("research_answer", ""),
            feedback=feedback,
            context=context,
            query=query,
        )
    else:
        # Initial research
        prompt = RESEARCH_PROMPT.format(
            context=context,
            query=query,
            feedback="N/A — this is the initial research.",
        )

    response = llm.invoke(prompt)
    answer = response.content

    logger.info(f"Research agent generated answer ({len(answer)} chars).")

    return {
        "retrieved_docs": retrieved_docs,
        "retrieved_context": context,
        "research_answer": answer,
        "sources": sources,
    }
