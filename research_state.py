from typing import TypedDict
from langchain_core.documents import Document


class ResearchState(TypedDict, total=False):
    question: str
    source: str                 # LOCAL / PUBMED / BOTH
    documents: list[Document]
    summary: str
    cited_summary: str
    reflection_status: str      # PASS / REVISE / RE_RETRIEVE / UNSAFE
    feedback: str
    scores: dict
    utility: float
    attempts: int               # Up to 2 summaries total
    low_confidence: bool
    error: str                  # Any retrieval failures
    route_type: str             # RESEARCH / CLARIFY / SAFETY
    next_task: str              # search / summarization / reflection / end
    stage: str
    reply: str
    original_question: str
    clarification: str
    awaiting_clarification: bool
    topic: str                  # short search topic from the router
    