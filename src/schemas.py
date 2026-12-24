from typing import Literal, Optional

from pydantic import BaseModel, Field


# Shared allowed values (prevents typos like "hybrd" or "HIGH" vs "high")
RetrievalMode = Literal["baseline", "hybrid", "hybrid_rerank"]
ConfidenceLevel = Literal["high", "medium", "low"]
DocumentStatus = Literal["active", "superseded"]


class DocumentChunk(BaseModel):
    """Represents ONE indexed legal/regulatory chunk shared by ChromaDB and BM25."""

    chunk_id: str = Field(
        ...,
        description="Unique ID (e.g., 'dpdp_2023_p07_c02') used to keep ChromaDB and BM25 in sync.",
    )
    doc_id: str = Field(
        ...,
        description="Short stable ID for the parent PDF (e.g., 'dpdp_act_2023').",
    )
    doc_title: str = Field(
        ...,
        description="Human-readable official title (e.g., 'Digital Personal Data Protection Act, 2023').",
    )
    regulator: str = Field(
        ...,
        description="Issuing authority (e.g., 'MeitY', 'RBI', 'SEBI', 'CBDT').",
    )
    section_ref: Optional[str] = Field(
        default=None,
        description="Exact legal clause if detected (e.g., 'Section 8(2)').",
    )
    parent_heading: Optional[str] = Field(
        default=None,
        description="Chapter or section heading for context (e.g., 'Chapter II - Obligations').",
    )
    page_number: int = Field(
        ...,
        ge=1,
        description="1-indexed PDF page number for exact citation verification.",
    )
    effective_date: Optional[str] = Field(
        default=None,
        description="Effective/issue date in ISO format (e.g., '2023-08-11').",
    )
    status: DocumentStatus = Field(
        default="active",
        description="Tracks whether the circular is currently in force or replaced.",
    )
    text: str = Field(
        ...,
        min_length=1,
        description="Clean chunk text (with contextual source header prepended during ingestion).",
    )


class QueryFilters(BaseModel):
    """Optional metadata filters sent by the user or React UI sidebar."""

    regulator: Optional[str] = None
    doc_id: Optional[str] = None
    year: Optional[int] = None
    status: DocumentStatus = "active"


class QueryRequest(BaseModel):
    """Incoming request payload for `POST /query`."""

    question: str = Field(..., min_length=3, max_length=1000)
    filters: Optional[QueryFilters] = None
    top_k: int = Field(default=5, ge=1, le=20)
    mode: RetrievalMode = Field(
        default="hybrid_rerank",
        description="Allows toggling Naive Baseline vs Hybrid vs Hybrid+Rerank live!",
    )


class Citation(BaseModel):
    """One verified source piece linked to a claim inside `QueryResponse.answer`."""

    chunk_id: str
    doc_title: str
    regulator: str
    section_ref: Optional[str] = None
    page_number: int = Field(..., ge=1)
    quote_snippet: str = Field(
        ...,
        description="Short verbatim excerpt shown in the React UI right-hand evidence panel.",
    )
    relevance_score: float = Field(
        ...,
        description="Score from dense similarity, RRF, or Cross-Encoder reranker.",
    )


class StageLatency(BaseModel):
    """Per-stage timing in milliseconds (powers the UI latency trace bar)."""

    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    llm_ms: float = 0.0
    total_ms: float = 0.0


class PipelineTrace(BaseModel):
    """Observability metadata explaining HOW the engine reached its answer."""

    mode: RetrievalMode
    rewritten_query: Optional[str] = None
    retrieved_count: int = 0
    reranked_count: int = 0
    latency: StageLatency = Field(default_factory=StageLatency)


class QueryResponse(BaseModel):
    """Structured response returned by `POST /query`."""

    answer: str = Field(
        ...,
        description="Grounded answer containing inline `[chunk_id]` tags (or safe abstention message).",
    )
    abstained: bool = Field(
        default=False,
        description="True when evidence was too weak and the system refused to guess.",
    )
    confidence_level: ConfidenceLevel = Field(
        default="medium",
        description="UI badge indicator derived from reranker score and citation coverage.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Verified source excerpts mapped directly to inline tags in `answer`.",
    )
    trace: PipelineTrace = Field(
        ...,
        description="Debug & UI observability info (mode used, rewrite if any, stage latencies).",
    )


class DocumentInfo(BaseModel):
    """Summary metadata for a document shown in the UI Document Vault."""

    doc_id: str
    doc_title: str
    regulator: str
    page_count: int
    chunk_count: int
    effective_date: Optional[str] = None
    status: DocumentStatus = "active"


class IngestResponse(BaseModel):
    """Returned after uploading and indexing a new PDF via `POST /documents/ingest`."""

    doc_id: str
    chunks_created: int
    status: str = "indexed"