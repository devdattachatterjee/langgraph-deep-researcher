"""
graph.py — LangGraph StateGraph Pipeline Definition (Section 7.3.2)

Wires all six agents as nodes in a directed LangGraph StateGraph.

Key architectural choices:
  • Web Search and Academic Paper Retrieval run as parallel branches (Section 10.4)
    to reduce end-to-end latency.
  • After Contradiction Detection, a conditional edge checks whether the agent
    requested re-retrieval (retry_sub_questions) and routes back to Web Search
    for one additional targeted pass before Report Generation.
  • All nodes share the same typed ResearchState bus (state.py).
"""

from __future__ import annotations
from langgraph.graph import StateGraph, END

from state import ResearchState, initial_state
import agents.query_understanding as query_understanding
import agents.web_search as web_search
import agents.paper_retrieval as paper_retrieval
import agents.summarization as summarization
import agents.contradiction_detection as contradiction_detection
import agents.report_generation as report_generation


# ─────────────────────────────────────────────
# Node wrappers
# (LangGraph nodes must return dicts, which are merged into state)
# ─────────────────────────────────────────────

def node_query_understanding(state: ResearchState) -> dict:
    return query_understanding.run(state)


def node_web_search(state: ResearchState) -> dict:
    return web_search.run(state)


def node_paper_retrieval(state: ResearchState) -> dict:
    return paper_retrieval.run(state)


def node_summarization(state: ResearchState) -> dict:
    return summarization.run(state)


def node_contradiction_detection(state: ResearchState) -> dict:
    return contradiction_detection.run(state)


def node_report_generation(state: ResearchState) -> dict:
    return report_generation.run(state)


def node_targeted_retrieval(state: ResearchState) -> dict:
    """
    Targeted re-retrieval triggered by high-severity contradictions (Section 5.5).
    Injects retry_sub_questions back into the query plan and calls Web Search again.
    """
    retry_sqs = state.get("retry_sub_questions", [])
    if not retry_sqs:
        return {}

    # Temporarily augment the query plan with adjudication sub-questions
    plan = state.get("query_plan")
    if plan is None:
        return {}

    from state import SubQuestion
    extra = [
        SubQuestion(id=f"retry_{i}", question=q, priority=10)
        for i, q in enumerate(retry_sqs)
    ]
    # Build augmented plan copy
    import copy
    augmented_plan = copy.deepcopy(plan)
    augmented_plan.sub_questions = extra

    augmented_state = dict(state)
    augmented_state["query_plan"] = augmented_plan
    augmented_state["retry_sub_questions"] = []   # clear to prevent infinite loop

    new_docs = web_search.run(augmented_state)
    # Restore original plan in returned delta
    return {
        "documents": new_docs.get("documents", []),
        "retry_sub_questions": [],
        "trace": new_docs.get("trace", []),
    }


# ─────────────────────────────────────────────
# Conditional routing
# ─────────────────────────────────────────────

def _should_retry(state: ResearchState) -> str:
    """Route to targeted re-retrieval if contradictions requested it."""
    if state.get("retry_sub_questions"):
        return "targeted_retrieval"
    return "report_generation"


# ─────────────────────────────────────────────
# Graph construction
# ─────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Construct and compile the six-agent LangGraph pipeline.

    Data flow:
        query_understanding
            ├── web_search ─┐
            └── paper_retrieval ─┤  (parallel fan-out / fan-in)
                                 ▼
                          summarization
                                 ▼
                    contradiction_detection
                                 ▼ (conditional)
                ┌────── targeted_retrieval ──┐
                │         (if retries)        │
                └─────────────────────────────┤
                                              ▼
                                     report_generation
                                             ▼
                                            END
    """
    builder = StateGraph(ResearchState)

    # ── Add nodes ─────────────────────────────────────────────────────
    builder.add_node("query_understanding",    node_query_understanding)
    builder.add_node("web_search",             node_web_search)
    builder.add_node("paper_retrieval",        node_paper_retrieval)
    builder.add_node("summarization",          node_summarization)
    builder.add_node("contradiction_detection",node_contradiction_detection)
    builder.add_node("targeted_retrieval",     node_targeted_retrieval)
    builder.add_node("report_generation",      node_report_generation)

    # ── Entry point ────────────────────────────────────────────────────
    builder.set_entry_point("query_understanding")

    # ── Fan-out: query_understanding → {web_search, paper_retrieval} ───
    builder.add_edge("query_understanding", "web_search")
    builder.add_edge("query_understanding", "paper_retrieval")

    # ── Fan-in: both retrieval nodes → summarization ───────────────────
    # LangGraph merges parallel branches by waiting for all predecessors.
    builder.add_edge("web_search",      "summarization")
    builder.add_edge("paper_retrieval", "summarization")

    # ── Linear: summarization → contradiction_detection ───────────────
    builder.add_edge("summarization", "contradiction_detection")

    # ── Conditional: contradiction_detection → targeted_retrieval | report_generation
    builder.add_conditional_edges(
        "contradiction_detection",
        _should_retry,
        {
            "targeted_retrieval": "targeted_retrieval",
            "report_generation":  "report_generation",
        },
    )

    # ── After targeted re-retrieval, re-summarize then generate report ─
    builder.add_edge("targeted_retrieval", "summarization")

    # ── Terminal ───────────────────────────────────────────────────────
    builder.add_edge("report_generation", END)

    return builder.compile()


# ─────────────────────────────────────────────
# Convenience runner
# ─────────────────────────────────────────────

def run_pipeline(query: str) -> ResearchState:
    """
    Execute the full pipeline for a natural-language research query.

    Args:
        query: The raw research question (e.g. "What is the competitive
               landscape for GLP-1 drugs?").

    Returns:
        The final ResearchState after all agents have run.
        Key fields:
          - state["report"]         — the generated markdown report
          - state["contradictions"] — list of ContradictionRecord objects
          - state["trace"]          — full agent reasoning trace
    """
    graph = build_graph()
    state = initial_state(query)
    result = graph.invoke(state)
    return result
