from __future__ import annotations

import time
from typing import Any, Literal

from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.sparse import SparseRetriever
from src.schemas import QueryFilters

RetrievalMode = Literal["baseline", "hybrid", "hybrid_rerank"]


class HybridRetriever:
    """
    Unified retriever supporting three modes for side-by-side comparison:
    - baseline: Dense vector search only
    - hybrid: Dense + BM25 fused with Reciprocal Rank Fusion (RRF)
    - hybrid_rerank: Dense + BM25 + RRF -> Cross-Encoder reranking
    """

    def __init__(
        self,
        dense_retriever: Any,
        sparse_retriever: SparseRetriever,
        reranker: CrossEncoderReranker | None = None,
        rrf_k: int = 60,
        dense_top_k: int = 20,
        sparse_top_k: int = 20,
    ) -> None:
        self.dense = dense_retriever
        self.sparse = sparse_retriever
        self.reranker = reranker
        self.rrf_k = rrf_k
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k

    def _dense_retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        """Adapt DenseRetriever.search() output into unified chunk dicts."""
        query_filters = QueryFilters(**filters) if isinstance(filters, dict) else filters
        raw_hits, dense_ms = self.dense.search(query, top_k=top_k, filters=query_filters)

        normalized: list[dict[str, Any]] = []
        for rank, (chunk, score) in enumerate(raw_hits, start=1):
            normalized.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "metadata": {
                        "doc_id": chunk.doc_id,
                        "doc_title": chunk.doc_title,
                        "regulator": chunk.regulator,
                        "section_ref": chunk.section_ref or "N/A",
                        "parent_heading": chunk.parent_heading,
                        "page_number": chunk.page_number,
                        "effective_date": chunk.effective_date,
                        "status": chunk.status,
                    },
                    "score": float(score),
                    "rank": rank,
                    "source": "dense",
                }
            )
        return normalized, dense_ms

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid_rerank",
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        """
        Run retrieval in the chosen mode.

        Returns:
            (results, latency_ms) where latency_ms contains per-stage timings.
        """
        t_start = time.perf_counter()
        latency_ms: dict[str, float] = {
            "dense_ms": 0.0,
            "sparse_ms": 0.0,
            "rrf_ms": 0.0,
            "rerank_ms": 0.0,
            "total_ms": 0.0,
        }

        if mode == "baseline":
            results, dense_ms = self._dense_retrieve(query, top_k=top_k, filters=filters)
            latency_ms["dense_ms"] = dense_ms
            latency_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
            return results, latency_ms

        # 1. Dense retrieval
        dense_hits, dense_ms = self._dense_retrieve(
            query, top_k=self.dense_top_k, filters=filters
        )
        latency_ms["dense_ms"] = dense_ms

        # 2. Sparse BM25 retrieval
        t0 = time.perf_counter()
        sparse_hits = self.sparse.retrieve(
            query, top_k=self.sparse_top_k, filters=filters
        )
        latency_ms["sparse_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # 3. Reciprocal Rank Fusion
        t0 = time.perf_counter()
        fused_top_k = top_k if mode == "hybrid" else max(self.dense_top_k, top_k)
        fused = reciprocal_rank_fusion(
            dense_hits,
            sparse_hits,
            k=self.rrf_k,
            top_k=fused_top_k,
        )
        latency_ms["rrf_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if mode == "hybrid":
            latency_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)
            return fused, latency_ms

        # 4. Cross-Encoder Reranking
        if self.reranker is None:
            self.reranker = CrossEncoderReranker()

        t0 = time.perf_counter()
        reranked = self.reranker.rerank(query, fused, top_k=top_k)
        latency_ms["rerank_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        latency_ms["total_ms"] = round((time.perf_counter() - t_start) * 1000, 2)

        return reranked, latency_ms
