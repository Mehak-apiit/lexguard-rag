from __future__ import annotations

import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from src.generation.citation_parser import parse_and_validate_citations
from src.generation.prompts import (
    ABSTENTION_MESSAGE,
    REWRITE_QUERY_PROMPT,
    SYSTEM_GROUNDED_PROMPT,
    USER_GROUNDED_TEMPLATE,
)


class ComplianceState(TypedDict, total=False):
    question: str
    filters: dict[str, Any] | None
    mode: Literal["baseline", "hybrid", "hybrid_rerank"]
    top_k: int
    rewritten_query: str | None
    retry_count: int
    retrieved_chunks: list[dict[str, Any]]
    evidence_score: float
    evidence_sufficient: bool
    answer: str
    citations: list[dict[str, Any]]
    abstained: bool
    confidence_level: Literal["high", "medium", "low"]
    latency_ms: dict[str, float]


def _format_context(chunks: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for c in chunks:
        meta = c.get("metadata", {})
        header = (
            f"[{c['chunk_id']}] "
            f"Source: {meta.get('doc_title', 'Unknown')} | "
            f"Section: {meta.get('section_ref', 'N/A')} | "
            f"Page: {meta.get('page_number', 'N/A')}"
        )
        blocks.append(f"{header}\n{c.get('text', '')}")
    return "\n\n---\n\n".join(blocks)


def _compute_confidence(score: float, abstained: bool) -> Literal["high", "medium", "low"]:
    if abstained:
        return "low"
    if score >= 0.75:
        return "high"
    if score >= 0.35:
        return "medium"
    return "low"


def build_compliance_graph(
    retriever: Any,
    llm_client: Any,
    min_evidence_score: float = 0.25,
    max_retries: int = 1,
):
    """
    Build and compile the stateful LangGraph workflow for LexGuard RAG.

    Expects:
    - retriever.retrieve(query, top_k=..., mode=..., filters=...) -> (chunks, latency_ms)
    - llm_client.invoke(messages_or_prompt) -> object with `.content` attribute (or str)
    """

    def _call_llm(system_prompt: str | None, user_prompt: str) -> str:
        if system_prompt:
            messages = [
                ("system", system_prompt),
                ("human", user_prompt),
            ]
            resp = llm_client.invoke(messages)
        else:
            resp = llm_client.invoke(user_prompt)
        return resp.content if hasattr(resp, "content") else str(resp)

    def retrieve_node(state: ComplianceState) -> ComplianceState:
        query = state.get("rewritten_query") or state["question"]
        chunks, retrieval_ms = retriever.retrieve(
            query=query,
            top_k=state.get("top_k", 5),
            mode=state.get("mode", "hybrid_rerank"),
            filters=state.get("filters"),
        )
        lat = dict(state.get("latency_ms", {}))
        lat.update(retrieval_ms)
        return {
            "retrieved_chunks": chunks,
            "latency_ms": lat,
        }

    def grade_evidence_node(state: ComplianceState) -> ComplianceState:
        chunks = state.get("retrieved_chunks", [])
        if not chunks:
            return {"evidence_score": 0.0, "evidence_sufficient": False}

        top = chunks[0]
        mode = state.get("mode", "hybrid_rerank")

        # Prefer normalized Cross-Encoder score; fall back to RRF score or generic score
        raw_score = (
            top.get("normalized_score")
            if top.get("normalized_score") is not None
            else top.get("rrf_score")
            if top.get("rrf_score") is not None
            else top.get("score", 0.0)
        )
        score = float(raw_score)

        # RRF scores are on a smaller scale (~0.01-0.03) than cosine/Cross-Encoder scores
        threshold = 0.015 if mode == "hybrid" else min_evidence_score
        sufficient = score >= threshold
        return {
            "evidence_score": round(score, 4),
            "evidence_sufficient": sufficient,
        }

    def rewrite_query_node(state: ComplianceState) -> ComplianceState:
        t0 = time.perf_counter()
        rewritten = _call_llm(
            system_prompt=None,
            user_prompt=REWRITE_QUERY_PROMPT.format(question=state["question"]),
        ).strip()
        lat = dict(state.get("latency_ms", {}))
        lat["rewrite_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "rewritten_query": rewritten,
            "retry_count": state.get("retry_count", 0) + 1,
            "latency_ms": lat,
        }

    def abstain_node(state: ComplianceState) -> ComplianceState:
        return {
            "answer": ABSTENTION_MESSAGE,
            "citations": [],
            "abstained": True,
            "confidence_level": "low",
        }

    def generate_node(state: ComplianceState) -> ComplianceState:
        t0 = time.perf_counter()
        context = _format_context(state.get("retrieved_chunks", []))
        user_prompt = USER_GROUNDED_TEMPLATE.format(
            context=context,
            question=state["question"],
        )
        raw_answer = _call_llm(SYSTEM_GROUNDED_PROMPT, user_prompt).strip()
        lat = dict(state.get("latency_ms", {}))
        lat["llm_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "answer": raw_answer,
            "abstained": False,
            "latency_ms": lat,
        }

    def verify_citations_node(state: ComplianceState) -> ComplianceState:
        cleaned_answer, citations = parse_and_validate_citations(
            state.get("answer", ""),
            state.get("retrieved_chunks", []),
        )
        confidence = _compute_confidence(
            state.get("evidence_score", 0.0),
            state.get("abstained", False),
        )
        return {
            "answer": cleaned_answer,
            "citations": citations,
            "confidence_level": confidence,
        }

    def route_after_grading(state: ComplianceState) -> str:
        if state.get("evidence_sufficient"):
            return "generate"
        if state.get("retry_count", 0) < max_retries:
            return "rewrite_query"
        return "abstain"

    workflow = StateGraph(ComplianceState)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_evidence", grade_evidence_node)
    workflow.add_node("rewrite_query", rewrite_query_node)
    workflow.add_node("abstain", abstain_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("verify_citations", verify_citations_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "grade_evidence")
    workflow.add_conditional_edges(
        "grade_evidence",
        route_after_grading,
        {
            "generate": "generate",
            "rewrite_query": "rewrite_query",
            "abstain": "abstain",
        },
    )
    workflow.add_edge("rewrite_query", "retrieve")
    workflow.add_edge("generate", "verify_citations")
    workflow.add_edge("verify_citations", END)
    workflow.add_edge("abstain", END)

    return workflow.compile()
