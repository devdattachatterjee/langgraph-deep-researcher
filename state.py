"""
state.py — Shared Typed State Schema
Autonomous Multi-Agent Research Workflow Engine
Capstone Project | Praxis Tech School, Kolkata
"""

from __future__ import annotations
from typing import Annotated, Any, List, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field
import operator


# ─────────────────────────────────────────────
# Sub-models used inside the state
# ─────────────────────────────────────────────

class SubQuestion(BaseModel):
    """A single prioritised sub-question derived from the raw query."""
    id: str                        # e.g. "sq1", "sq2"
    question: str
    priority: int                  # 1 = highest
    domain_hint: Optional[str] = None   # e.g. "investment", "legal"


class QueryPlan(BaseModel):
    """Structured output of the Query Understanding Agent (Section 5.1)."""
    raw_query: str
    sub_questions: List[SubQuestion]
    entities: List[str] = Field(default_factory=list)   # named entities extracted
    research_domain: str = "general"                    # one of: investment, legal, pharma, consulting, general
    confidence: float = 1.0


class RetrievedDocument(BaseModel):
    """Normalised document schema produced by Web Search & Paper Retrieval agents (Sections 5.2-5.3)."""
    doc_id: str
    source_url: str
    source_name: str
    retrieval_timestamp: str
    sub_question_id: str           # which sub-question this addresses
    text: str                      # extracted text content
    source_type: str = "web"       # "web" | "academic"
    title: Optional[str] = None
    authors: Optional[List[str]] = None
    year: Optional[int] = None


class DocumentSummary(BaseModel):
    """Per-document or cross-document summary produced by the Summarization Agent (Section 5.4)."""
    summary_id: str
    sub_question_id: str
    summary_type: str              # "per_document" | "cross_document"
    doc_ids: List[str]             # source doc_ids this summary covers
    text: str
    key_claims: List[str] = Field(default_factory=list)
    confidence: float = 1.0


class ContradictionRecord(BaseModel):
    """A flagged contradiction from the Contradiction Detection Agent (Section 5.5)."""
    contradiction_id: str
    sub_question_id: str
    summary_ids: List[str]         # the two summaries that conflict
    source_names: List[str]        # human-readable source attribution
    claim_a: str                   # what source A says
    claim_b: str                   # what source B says
    description: str               # plain-language explanation
    severity: float                # 0.0 – 1.0
    nli_label: str = "contradiction"


class AgentTrace(BaseModel):
    """One Reason–Act–Observe–Reflect cycle entry for auditability (Section 4.1)."""
    agent: str
    step: int
    thought: str
    action: str
    observation: str
    reflect: Optional[str] = None
    confidence: float = 1.0


# ─────────────────────────────────────────────
# Top-level LangGraph state
# ─────────────────────────────────────────────

class ResearchState(TypedDict):
    """
    The single shared typed state bus passed through all six LangGraph nodes.
    Every agent reads relevant fields and appends / overwrites its outputs.
    Annotations with operator.add allow LangGraph to merge list fields
    from parallel branches (e.g. web search + paper retrieval running concurrently).
    """

    # ── Input ──────────────────────────────────────────────────────────
    query: str                                          # raw user query

    # ── Query Understanding Agent output (Section 5.1) ─────────────────
    query_plan: Optional[QueryPlan]

    # ── Retrieved documents (Sections 5.2 & 5.3) ───────────────────────
    documents: Annotated[List[RetrievedDocument], operator.add]
    unresolved_sub_questions: Annotated[List[str], operator.add]

    # ── Summarization Agent output (Section 5.4) ───────────────────────
    summaries: Annotated[List[DocumentSummary], operator.add]

    # ── Contradiction Detection Agent output (Section 5.5) ─────────────
    contradictions: Annotated[List[ContradictionRecord], operator.add]

    # ── Report Generation Agent output (Section 5.6) ───────────────────
    report: Optional[str]

    # ── Audit trail (Section 4.1) ───────────────────────────────────────
    trace: Annotated[List[AgentTrace], operator.add]

    # ── Internal / cross-agent signals ─────────────────────────────────
    retry_sub_questions: Annotated[List[str], operator.add]   # triggered by Contradiction Agent
    low_confidence_flags: Annotated[List[str], operator.add]  # agent name if max retries reached


def initial_state(query: str) -> ResearchState:
    """Create a blank state for a new query."""
    return ResearchState(
        query=query,
        query_plan=None,
        documents=[],
        unresolved_sub_questions=[],
        summaries=[],
        contradictions=[],
        report=None,
        trace=[],
        retry_sub_questions=[],
        low_confidence_flags=[],
    )
