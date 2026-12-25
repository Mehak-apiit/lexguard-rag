from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.generation.graph import build_compliance_graph
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import SparseRetriever

load_dotenv()

router = APIRouter()

DATA_RAW_DIR = Path("data/raw")
PROCESSED_CHUNKS_PATH = Path("data/processed/chunks.jsonl")
EVAL_RESULTS_PATH = Path("data/eval/latest_results.json")

# Cached singleton so models load only once per server startup
_GRAPH_CACHE: Any = None
_RETRIEVER_CACHE: HybridRetriever | None = None


def _get_retriever() -> HybridRetriever:
    global _RETRIEVER_CACHE
    if _RETRIEVER_CACHE is None:
        dense = DenseRetriever()
        sparse = SparseRetriever()
        reranker = CrossEncoderReranker()
        _RETRIEVER_CACHE = HybridRetriever(
            dense_retriever=dense,
            sparse_retriever=sparse,
            reranker=reranker,
        )
    return _RETRIEVER_CACHE


def _get_llm() -> Any:
    """Lazy-load ChatGroq from environment / .env."""
    from langchain_groq import ChatGroq

    model_name = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
    return ChatGroq(
        model=model_name,
        temperature=0.0,
    )


def _get_graph() -> Any:
    global _GRAPH_CACHE
    if _GRAPH_CACHE is None:
        retriever = _get_retriever()
        llm = _get_llm()
        _GRAPH_CACHE = build_compliance_graph(
            retriever=retriever,
            llm_client=llm,
            min_evidence_score=0.25,
            max_retries=1,
        )
    return _GRAPH_CACHE


# --- Pydantic Schemas ---


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Compliance or legal question")
    mode: Literal["baseline", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=5, ge=1, le=20)
    filters: dict[str, Any] | None = None


class CitationOut(BaseModel):
    chunk_id: str
    doc_title: str
    section_ref: str
    page_number: int | None = None
    quote_snippet: str
    relevance_score: float


class QueryResponse(BaseModel):
    answer: str
    abstained: bool
    confidence_level: Literal["high", "medium", "low"]
    citations: list[CitationOut]
    rewritten_query: str | None = None
    evidence_score: float = 0.0
    latency_ms: dict[str, float] = Field(default_factory=dict)


# --- Endpoints ---


@router.get("/health")
def health_check() -> dict[str, Any]:
    raw_pdfs = list(DATA_RAW_DIR.glob("*.pdf")) if DATA_RAW_DIR.exists() else []
    chunk_count = 0
    if PROCESSED_CHUNKS_PATH.exists():
        with PROCESSED_CHUNKS_PATH.open("r", encoding="utf-8") as f:
            chunk_count = sum(1 for _ in f)
    return {
        "status": "ok",
        "documents_count": len(raw_pdfs),
        "chunks_count": chunk_count,
    }


@router.get("/documents")
def list_documents() -> dict[str, Any]:
    if not DATA_RAW_DIR.exists():
        return {"documents": []}

    docs = []
    for pdf in sorted(DATA_RAW_DIR.glob("*.pdf")):
        docs.append(
            {
                "filename": pdf.name,
                "size_kb": round(pdf.stat().st_size / 1024, 1),
            }
        )
    return {"documents": docs}


@router.post("/documents/ingest")
async def ingest_document(file: UploadFile = File(...)) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    dest = DATA_RAW_DIR / Path(file.filename).name
    with dest.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return {
        "status": "uploaded",
        "filename": dest.name,
        "message": "PDF saved to data/raw/. Run indexer.py to update ChromaDB & BM25.",
    }


@router.post("/query", response_model=QueryResponse)
def query_compliance(payload: QueryRequest) -> QueryResponse:
    try:
        graph = _get_graph()
        final_state = graph.invoke(
            {
                "question": payload.question,
                "mode": payload.mode,
                "top_k": payload.top_k,
                "filters": payload.filters,
                "retry_count": 0,
            }
        )
        return QueryResponse(
            answer=final_state.get("answer", ""),
            abstained=final_state.get("abstained", False),
            confidence_level=final_state.get("confidence_level", "low"),
            citations=final_state.get("citations", []),
            rewritten_query=final_state.get("rewritten_query"),
            evidence_score=final_state.get("evidence_score", 0.0),
            latency_ms=final_state.get("latency_ms", {}),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/eval/latest")
def get_latest_eval() -> dict[str, Any]:
    if not EVAL_RESULTS_PATH.exists():
        return {
            "status": "not_run",
            "message": "No evaluation report found yet. Run Day 11 eval script first.",
            "results": [],
        }
    with EVAL_RESULTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)
