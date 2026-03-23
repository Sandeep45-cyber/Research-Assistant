"""
Verification Agent — fact-checks the research answer against source documents.
"""
import logging
from langchain_groq import ChatGroq
from app.config import settings
from app.agents.state import ResearchState

logger = logging.getLogger(__name__)

llm = ChatGroq(
    api_key=settings.groq_api_key,
    model_name=settings.groq_model_name,
    temperature=0.0,
    max_tokens=2048,
)

VERIFICATION_PROMPT = """You are a rigorous fact-checking agent. Your job is to verify a research answer 
against the original source documents. You must be thorough but fair.

## Source Documents (Ground Truth):
{context}

## Research Answer to Verify:
{answer}

## User's Original Question:
{query}

## Verification Checklist — evaluate each:
1. **Factual Accuracy**: Are all claims in the answer supported by the source documents?
2. **Hallucination Detection**: Does the answer contain information NOT present in the sources?
3. **Completeness**: Does the answer adequately address the user's question given available sources?
4. **Logical Consistency**: Is the answer internally consistent and logically sound?
5. **Source Attribution**: Are claims properly attributed to sources?

## Your Response Format:
VERDICT: [PASS or NEEDS_REVISION]

FEEDBACK:
- [Specific issue 1, if any]
- [Specific issue 2, if any]
- ...

If PASS: briefly state why the answer is satisfactory.
If NEEDS_REVISION: list SPECIFIC issues that need to be fixed, referencing exact claims and sources.
"""


def verification_agent(state: ResearchState) -> dict:
    """
    Verification Agent node — fact-checks the research answer.

    Outputs PASS or NEEDS_REVISION with specific feedback.
    """
    answer = state.get("research_answer", "")
    context = state.get("retrieved_context", "")
    query = state.get("query", "")
    revision_count = state.get("revision_count", 0)

    logger.info(f"Verification agent invoked (revision #{revision_count}).")

    prompt = VERIFICATION_PROMPT.format(
        context=context,
        answer=answer,
        query=query,
    )

    response = llm.invoke(prompt)
    verification_text = response.content

    # Parse the verdict
    verdict = "PASS"
    feedback = verification_text

    if "NEEDS_REVISION" in verification_text.upper():
        verdict = "NEEDS_REVISION"
        # Extract feedback after FEEDBACK: marker
        if "FEEDBACK:" in verification_text:
            feedback = verification_text.split("FEEDBACK:", 1)[1].strip()
        else:
            feedback = verification_text
    elif "PASS" in verification_text.upper():
        verdict = "PASS"
        if "FEEDBACK:" in verification_text:
            feedback = verification_text.split("FEEDBACK:", 1)[1].strip()

    logger.info(
        f"Verification result: {verdict} (revision #{revision_count}). "
        f"Feedback: {feedback[:200]}..."
    )

    return {
        "verification_result": verdict,
        "verification_feedback": feedback,
    }
