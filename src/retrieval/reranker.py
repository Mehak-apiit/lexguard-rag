from __future__ import annotations

import math
from typing import Any

from sentence_transformers import CrossEncoder


def _sigmoid(x: float) -> float:
    """Convert raw Cross-Encoder logit into a 0..1 probability-like score."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


class CrossEncoderReranker:
    """Re-scores candidate chunks jointly against the user query."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model_name = model_name
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Score each (query, candidate_text) pair and return top_k sorted descending.

        Preserves original retrieval metadata and adds:
        - rerank_score: raw Cross-Encoder logit (higher is better)
        - normalized_score: sigmoid(rerank_score) in [0, 1]
        - rank: new 1-based rank after reranking
        """
        if not candidates:
            return []

        pairs = [(query, c.get("text", "")) for c in candidates]
        raw_scores = self.model.predict(pairs)

        reranked: list[dict[str, Any]] = []
        for candidate, raw_score in zip(candidates, raw_scores):
            score_val = float(raw_score)
            item = dict(candidate)
            item["rerank_score"] = score_val
            item["normalized_score"] = _sigmoid(score_val)
            reranked.append(item)

        reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
        top_results = reranked[:top_k]

        for idx, item in enumerate(top_results, start=1):
            item["rank"] = idx

        return top_results
