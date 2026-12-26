from __future__ import annotations

import re
from typing import Any

# Matches [chunk_id] markers while ignoring normal markdown links like [text](url)
CITATION_PATTERN = re.compile(r"[\[\u3010]\s*([a-zA-Z0-9_:-]+)\s*[\]\u3011]")




def parse_and_validate_citations(
    answer: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Validate every [chunk_id] in `answer` against `retrieved_chunks`.

    - Strips any fabricated [chunk_id] that was NOT in the retrieved context.
    - Returns (cleaned_answer, citations_list) preserving order of first appearance.
    """
    chunk_map: dict[str, dict[str, Any]] = {
        c["chunk_id"]: c for c in retrieved_chunks if "chunk_id" in c
    }

    seen_ids: list[str] = []
    invalid_ids: set[str] = set()

    for match in CITATION_PATTERN.finditer(answer):
        cid = match.group(1)
        if cid in chunk_map:
            if cid not in seen_ids:
                seen_ids.append(cid)
        else:
            invalid_ids.add(cid)

    cleaned_answer = answer
    for bad_id in invalid_ids:
        cleaned_answer = cleaned_answer.replace(f"[{bad_id}]", "")
    # Clean up double spaces created by stripping invalid tags
    cleaned_answer = re.sub(r" {2,}", " ", cleaned_answer).strip()

    citations: list[dict[str, Any]] = []
    for cid in seen_ids:
        chunk = chunk_map[cid]
        meta = chunk.get("metadata", {})
        text = chunk.get("text", "")
        snippet = text[:280].strip() + ("..." if len(text) > 280 else "")

        citations.append(
            {
                "chunk_id": cid,
                "doc_title": meta.get("doc_title") or meta.get("source") or "Unknown Document",
                "section_ref": meta.get("section_ref") or "N/A",
                "page_number": meta.get("page_number"),
                "quote_snippet": snippet,
                "relevance_score": round(
                    float(
                        chunk.get("normalized_score")
                        or chunk.get("rerank_score")
                        or chunk.get("rrf_score")
                        or chunk.get("score")
                        or 0.0
                    ),
                    4,
                ),
            }
        )

    return cleaned_answer, citations
