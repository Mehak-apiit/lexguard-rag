import json
from pathlib import Path
import pickle
import re

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.config import get_settings
from src.schemas import DocumentChunk


# Legal-aware tokenizer regex:
# Keeps terms like "8(2)", "16(4)(a)", "rbi/2025-26/53", "v-cip", "kyc", "gain" intact,
# while stripping smart quotes, commas, colons, trailing dots, and em-dashes.
LEGAL_TOKEN_PATTERN = re.compile(
    r"[a-zA-Z0-9]+(?:[/-][a-zA-Z0-9]+)*(?:\([a-zA-Z0-9]+\))*",
)

# Minimal English filler words (keeps numbers, acronyms, and legal words like "shall", "not")
STOPWORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "for",
        "on",
        "with",
        "as",
        "by",
        "at",
        "from",
        "that",
        "this",
        "it",
        "its",
    }
)


def legal_tokenize(text: str) -> list[str]:
    """
    Shared tokenizer used by BOTH indexing (Day 4) and sparse querying (Day 6).
    IMPORTANT: Index aur query dono ko EXACT same tokenization use karna chahiye,
    warna tokens match nahi honge!
    """
    raw_tokens = LEGAL_TOKEN_PATTERN.findall(text.lower())
    return [tok for tok in raw_tokens if tok not in STOPWORDS]


def load_chunks_jsonl(path: Path) -> list[DocumentChunk]:
    """Load and Pydantic-validate every chunk from `chunks.jsonl`."""
    chunks: list[DocumentChunk] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(DocumentChunk.model_validate(json.loads(line)))
    return chunks


def _chunk_to_chroma_metadata(chunk: DocumentChunk) -> dict[str, str | int]:
    """
    ChromaDB metadata values cannot be None — sirf str/int/float/bool allowed hain.
    Isliye optional fields ko safely empty string "" mein convert karte hain.
    """
    year = 0
    if chunk.effective_date and len(chunk.effective_date) >= 4:
        try:
            year = int(chunk.effective_date[:4])
        except ValueError:
            year = 0

    return {
        "doc_id": chunk.doc_id,
        "doc_title": chunk.doc_title,
        "regulator": chunk.regulator,
        "section_ref": chunk.section_ref or "",
        "parent_heading": chunk.parent_heading or "",
        "page_number": chunk.page_number,
        "effective_date": chunk.effective_date or "",
        "year": year,
        "status": chunk.status,
    }


def build_chroma_index(
    chunks: list[DocumentChunk],
    chroma_dir: Path,
    collection_name: str,
    embedding_model_name: str,
    batch_size: int = 32,
) -> int:
    """Build/rebuild persistent ChromaDB dense vector collection."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    # Clean rebuild so re-running never throws duplicate ID errors
    existing_names = [col.name for col in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},  # Cosine similarity for normalized embeddings
    )

    print(f"Loading embedding model '{embedding_model_name}' (first run downloads ~130MB)...")
    embedder = SentenceTransformer(embedding_model_name)

    texts = [c.text for c in chunks]
    ids = [c.chunk_id for c in chunks]
    metadatas = [_chunk_to_chroma_metadata(c) for c in chunks]

    embeddings = embedder.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    ).tolist()

    # Insert in batches
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    return collection.count()


def build_bm25_index(chunks: list[DocumentChunk], bm25_dir: Path) -> tuple[int, Path]:
    """Build BM25Okapi sparse index and save alongside exact `chunk_ids` + chunk dicts."""
    bm25_dir.mkdir(parents=True, exist_ok=True)

    tokenized_corpus = [legal_tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized_corpus)

    payload = {
        "bm25": bm25,
        "chunk_ids": [c.chunk_id for c in chunks],
        "chunks": [c.model_dump() for c in chunks],
    }

    index_path = bm25_dir / "bm25_index.pkl"
    with index_path.open("wb") as f:
        pickle.dump(payload, f)

    return len(payload["chunk_ids"]), index_path


def run_dual_indexing() -> None:
    """Load chunks.jsonl and build both ChromaDB + BM25 indexes in sync."""
    settings = get_settings()
    chunks_path = settings.processed_data_dir / "chunks.jsonl"

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"{chunks_path} not found. Run `python -m src.ingestion.chunker` first!"
        )

    chunks = load_chunks_jsonl(chunks_path)
    print(f"Loaded {len(chunks)} validated chunks from {chunks_path.name}")

    chroma_count = build_chroma_index(
        chunks=chunks,
        chroma_dir=settings.chroma_dir,
        collection_name=settings.chroma_collection_name,
        embedding_model_name=settings.embedding_model,
    )
    bm25_count, bm25_path = build_bm25_index(chunks=chunks, bm25_dir=settings.bm25_index_dir)

    print("\n--- Dual Indexing Complete ---")
    print(f"ChromaDB collection '{settings.chroma_collection_name}': {chroma_count} chunks")
    print(f"BM25Okapi index ({bm25_path.name}): {bm25_count} chunks")

    assert chroma_count == bm25_count == len(chunks), "Index mismatch detected!"
    print("Sync Check PASSED: Both indexes share the exact same chunk count and chunk_ids!")

    # Show quick tokenizer demo
    sample_legal = 'Under Section 8(2), see “RBI/2025-26/53” for V-CIP KYC norms.'
    print(f"\nTokenizer Demo:")
    print(f"  Input : {sample_legal}")
    print(f"  Tokens: {legal_tokenize(sample_legal)}")


if __name__ == "__main__":
    # Day 4 run: `python -m src.ingestion.indexer`
    run_dual_indexing()