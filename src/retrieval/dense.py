"""
LexGuard RAG — Day 5: Dense Semantic Retriever (`src/retrieval/dense.py`)

Kaam (Purpose):
User ke question ko local embedding model (`BAAI/bge-small-en-v1.5`) se vector
mein convert karta hai aur ChromaDB se cosine similarity ke basis par top-K
sabse similar legal chunks laata hai.
"""

import time
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.schemas import DocumentChunk, QueryFilters


class DenseRetriever:
    """ChromaDB + SentenceTransformer wrapper for semantic vector search."""

    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        self.collection = self.client.get_collection(name=settings.chroma_collection_name)
        # Same embedding model used during Day 4 indexing!
        self.embedder = SentenceTransformer(settings.embedding_model)

    @staticmethod
    def _build_chroma_where(filters: QueryFilters | None) -> dict[str, Any] | None:
        """Convert Pydantic QueryFilters into ChromaDB's `where` filter syntax."""
        if not filters:
            return None

        conditions: list[dict[str, Any]] = []
        if filters.regulator:
            conditions.append({"regulator": filters.regulator})
        if filters.doc_id:
            conditions.append({"doc_id": filters.doc_id})
        if filters.year:
            conditions.append({"year": filters.year})
        if filters.status:
            conditions.append({"status": filters.status})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: QueryFilters | None = None,
    ) -> tuple[list[tuple[DocumentChunk, float]], float]:
        """
        Query ko ChromaDB mein search karta hai.
        Returns: (list of (DocumentChunk, cosine_similarity), latency_ms)
        """
        t0 = time.perf_counter()
        k = top_k or self.settings.dense_top_k
        where = self._build_chroma_where(filters)

        query_embedding = self.embedder.encode(
            [query],
            normalize_embeddings=True,
        ).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        hits: list[tuple[DocumentChunk, float]] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Chroma cosine distance = 1 - cosine_similarity -> flip back so higher = better
            similarity = round(1.0 - float(dist), 4)
            chunk = DocumentChunk(
                chunk_id=chunk_id,
                doc_id=str(meta.get("doc_id", "")),
                doc_title=str(meta.get("doc_title", "")),
                regulator=str(meta.get("regulator", "")),
                section_ref=meta.get("section_ref") or None,
                parent_heading=meta.get("parent_heading") or None,
                page_number=int(meta.get("page_number", 1)),
                effective_date=meta.get("effective_date") or None,
                status=meta.get("status", "active"),
                text=text,
            )
            hits.append((chunk, similarity))

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return hits, latency_ms


if __name__ == "__main__":
    # Quick standalone test: `python -m src.retrieval.dense`
    retriever = DenseRetriever()
    hits, ms = retriever.search("verifiable consent for children personal data", top_k=3)
    print(f"Dense search returned {len(hits)} hits in {ms} ms:\n")
    for chunk, score in hits:
        print(f"  [{score:.4f}] {chunk.chunk_id} | {chunk.section_ref} | Page {chunk.page_number}")