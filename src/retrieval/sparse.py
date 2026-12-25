from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

# Keeps legal references like "16(4)", "8(2)(b)", "KYC", "NBFC", "DPDP" intact
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+(?:\([a-zA-Z0-9]+\))*")


def tokenize_legal(text: str) -> list[str]:
    """Lowercase and tokenize text while preserving section/clause numbers."""
    return [tok.lower() for tok in TOKEN_PATTERN.findall(text)]


def _matches_filters(metadata: dict[str, Any], filters: dict[str, Any] | None) -> bool:
    """Return True if chunk metadata satisfies all requested equality filters."""
    if not filters:
        return True
    for key, value in filters.items():
        if value is None:
            continue
        if metadata.get(key) != value:
            return False
    return True


class SparseRetriever:
    """BM25Okapi keyword retriever synced on the same chunk_id as ChromaDB."""

    def __init__(
        self,
        index_path: str | Path = "data/bm25_index/bm25_index.pkl",
    ) -> None:
        self.index_path = Path(index_path)
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"BM25 index not found at {self.index_path}. Run indexer.py first."
            )

        with self.index_path.open("rb") as f:
            payload = pickle.load(f)

        # Supports dicts saved as {"bm25": ..., "chunks": ...} or similar keys
        self.bm25: BM25Okapi = payload["bm25"]
        self.chunks: list[dict[str, Any]] = payload["chunks"]

    def retrieve(
        self,
        query: str,
        top_k: int = 20,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return top_k matching chunks sorted by BM25 score descending."""
        query_tokens = tokenize_legal(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        scored_results: list[tuple[float, dict[str, Any]]] = []
        for idx, score in enumerate(scores):
            if score <= 0:
                continue
            chunk = self.chunks[idx]
            metadata = chunk.get("metadata", chunk)
            if not _matches_filters(metadata, filters):
                continue
            scored_results.append((float(score), chunk))

        scored_results.sort(key=lambda item: item[0], reverse=True)

        results: list[dict[str, Any]] = []
        for rank, (score, chunk) in enumerate(scored_results[:top_k], start=1):
            results.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "text": chunk.get("text", ""),
                    "metadata": chunk.get("metadata", {}),
                    "score": score,
                    "rank": rank,
                    "source": "sparse",
                }
            )
        return results
