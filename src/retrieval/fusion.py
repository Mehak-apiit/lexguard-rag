from __future__ import annotations

from typing import Any


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    sparse_results: list[dict[str, Any]],
    k: int = 60,
    w_dense: float = 1.0,
    w_sparse: float = 1.0,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Combine ranked dense and sparse retrieval results using Reciprocal Rank Fusion.

    RRF_Score(d) = sum(w_r / (k + rank_r(d)))  where rank_r(d) is 1-based.
    """
    if k < 0:
        raise ValueError(f"RRF constant k must be non-negative, got {k}")

    fused: dict[str, dict[str, Any]] = {}

    def _add_list(
        results: list[dict[str, Any]],
        weight: float,
        rank_field: str,
        score_field: str,
    ) -> None:
        for idx, item in enumerate(results, start=1):
            chunk_id = item["chunk_id"]
            if chunk_id not in fused:
                fused[chunk_id] = {
                    "chunk_id": chunk_id,
                    "text": item.get("text", ""),
                    "metadata": item.get("metadata", {}),
                    "rrf_score": 0.0,
                    "dense_rank": None,
                    "sparse_rank": None,
                    "dense_score": None,
                    "sparse_score": None,
                }
            fused[chunk_id]["rrf_score"] += weight / (k + idx)
            fused[chunk_id][rank_field] = idx
            fused[chunk_id][score_field] = item.get("score")

    _add_list(dense_results, w_dense, "dense_rank", "dense_score")
    _add_list(sparse_results, w_sparse, "sparse_rank", "sparse_score")

    # Deterministic tie-break: higher RRF score first, then chunk_id ascending
    ranked = sorted(
        fused.values(),
        key=lambda x: (-x["rrf_score"], x["chunk_id"]),
    )

    if top_k is not None:
        ranked = ranked[:top_k]

    for final_rank, item in enumerate(ranked, start=1):
        item["rank"] = final_rank

    return ranked
