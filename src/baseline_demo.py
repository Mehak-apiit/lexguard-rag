"""
LexGuard RAG — Day 5: Naive Baseline RAG Demo (`src/baseline_demo.py`)

Kaam (Purpose):
Advanced features (BM25, RRF, Reranking, LangGraph, Abstention) add karne se
PEHLE ek simple dense-only RAG run karke dekhte hain — taaki tum khud apni
aankhon se dekho ki Naive RAG kahan fail hota hai!

Run with:
    python -m src.baseline_demo
"""

from src.generation.llm_client import LLMClient
from src.retrieval.dense import DenseRetriever


BASELINE_SYSTEM_PROMPT = (
    "You are a legal compliance assistant. Answer the user's question using the provided context."
)

TEST_QUESTIONS = [
    (
        "1. SEMANTIC QUERY (Naive RAG usually handles this okay)",
        "What must a Data Fiduciary do before processing a child's personal data?",
    ),
    (
        "2. EXACT CIRCULAR / CLAUSE QUERY (Tests why BM25 Hybrid Search is needed)",
        "What are the revised instructions under RBI/2025-26/53 for periodic updation of KYC?",
    ),
    (
        "3. OUT-OF-SCOPE TRAP (Tests why Reranker Threshold + Abstention Gate are needed)",
        "What is the US HIPAA penalty for a medical data breach?",
    ),
]


def run_baseline() -> None:
    retriever = DenseRetriever()
    llm = LLMClient()

    print("=" * 72)
    print("LEXGUARD RAG — DAY 5 NAIVE BASELINE (DENSE-ONLY, NO RERANK, NO GATE)")
    print("=" * 72)

    for label, question in TEST_QUESTIONS:
        print(f"\n{label}")
        print(f"Question: {question}")

        hits, dense_ms = retriever.search(question, top_k=3)
        print(f"\nTop-3 Dense Hits ({dense_ms} ms):")
        context_parts: list[str] = []
        for chunk, score in hits:
            print(f"  - [{score:.4f}] {chunk.chunk_id} | {chunk.section_ref} | Page {chunk.page_number}")
            context_parts.append(chunk.text)

        context = "\n\n---\n\n".join(context_parts)
        user_prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

        answer, llm_ms = llm.generate(BASELINE_SYSTEM_PROMPT, user_prompt)
        print(f"\nAnswer ({llm_ms} ms):\n{answer}")
        print("-" * 72)


if __name__ == "__main__":
    run_baseline()