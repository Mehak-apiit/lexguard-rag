# LexGuard RAG — Hybrid Legal & Financial Compliance Engine

A containerized, full-stack Retrieval-Augmented Generation (RAG) compliance audit engine built for Indian regulatory documents (**DPDP Act 2023** and **RBI KYC Directions**). It combines dense vector search, sparse BM25 keyword matching, Reciprocal Rank Fusion (RRF), and Cross-Encoder reranking with a LangGraph generation pipeline and a React dashboard showing verified citations, confidence scoring, and stage-by-stage latency telemetry.

## Architecture Overview

```text
Regulatory PDFs (DPDP Act 2023, RBI KYC)
        │
        ▼
  Ingestion Pipeline (PyMuPDF → Chunker → 93 chunks)
        │
        ├──► Dense Index (ChromaDB + BAAI/bge-small-en-v1.5)
        └──► Sparse Index (BM25Okapi)
                │
                ▼
      Hybrid Retrieval & RRF Fusion (rrf_k=60)
                │
                ▼
  Cross-Encoder Reranker (ms-marco-MiniLM-L-6-v2)
                │
                ▼
   LangGraph Pipeline + Groq (llama-3.3-70b-versatile)
     • Verified chunk-level citations
     • Evidence score & confidence badge
     • Out-of-scope abstention guardrail
                │
                ▼
   FastAPI Backend (:8000) ◄──► React + Vite + Tailwind UI (:5173)
```

## Key Features

- **Three Selectable Retrieval Modes**
  - **Baseline (`baseline`):** Dense vector search only using ChromaDB and `BAAI/bge-small-en-v1.5`.
  - **Hybrid (`hybrid`):** Combines Dense vector retrieval (`top_k=20`) and Sparse `BM25Okapi` keyword retrieval (`top_k=20`) fused with Reciprocal Rank Fusion (`rrf_k=60`).
  - **Hybrid + Rerank (`hybrid_rerank`):** Reranks RRF candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` to select the final top 5 evidence chunks.
- **Grounded Answers & Abstention Guardrails:** Returns answers with exact chunk-level citations (e.g., `[dpdp_act_2023_p21_c01]`), evidence score, and confidence level, while abstaining on out-of-scope queries (such as non-Indian regulations).
- **Real-Time Stage Latency Breakdown:** Displays per-request timing (ms) across dense retrieval, sparse retrieval, RRF fusion, reranking, total retrieval, and LLM generation.
- **Full-Stack Docker Setup:** Orchestrates both the FastAPI backend (optimized with CPU-only PyTorch to avoid multi-GB CUDA downloads) and React frontend via Docker Compose, with `./data` mounted as a persistent volume.

## Indexed Corpus

| Document | Description |
| :--- | :--- |
| `dpdp_act_2023.pdf` | Digital Personal Data Protection Act, 2023 |
| `rbi_kyc_master_direction.pdf` | RBI Master Direction on KYC |
| `rbi_kyc_periodic_updation_2025.pdf` | RBI KYC Periodic Updation Guidelines (2025) |

- **Total Indexed:** 3 PDFs parsed into **93 chunks** (headers/footers stripped via PyMuPDF).
- **Retrieval Config:** `dense=20`, `sparse=20`, `final=5`, `rrf_k=60`.

## Evaluation Snapshot

| Mode | Hit Rate | Abstention Rate |
| :--- | :---: | :---: |
| `baseline` (Dense only) | 100% | 0% |
| `hybrid` (Dense + BM25 + RRF) | 0% | 100% |
| `hybrid_rerank` (RRF + Cross-Encoder) | **100%** | **100%** |

## Tech Stack

- **Backend & AI:** Python 3.11, FastAPI, Pydantic, LangGraph, Groq (`llama-3.3-70b-versatile`)
- **Ingestion & Retrieval:** PyMuPDF (`fitz`), ChromaDB, `rank-bm25`, `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), PyTorch (CPU)
- **Frontend:** React, Vite, Tailwind CSS, `lucide-react`
- **DevOps & Testing:** Docker, Docker Compose, `pytest`

## Project Structure

```text
lexguard-rag/
├── data/                   # Raw regulatory PDFs, chunks.jsonl, and ChromaDB index
├── src/
│   ├── api/                # FastAPI endpoints (/health, query)
│   ├── ingestion/          # PDF parser, chunker, ChromaDB & BM25 indexer
│   ├── retrieval/          # Dense, sparse, hybrid RRF, and reranker modules
│   ├── generation/         # LangGraph workflow & LLM prompting
│   ├── evaluation/         # Evaluation runner across all 3 retrieval modes
│   └── config.py           # Centralized model & retrieval configuration
├── tests/                  # Unit tests (e.g., test_chunker.py)
├── ui/                     # React + Vite + Tailwind CSS frontend
├── .dockerignore
├── Dockerfile              # FastAPI backend (CPU-only PyTorch)
├── docker-compose.yml      # Multi-service orchestration
└── requirements.txt
```

## Quick Start (Docker)

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Mehak-apiit/lexguard-rag.git](https://github.com/Mehak-apiit/lexguard-rag.git)
   cd lexguard-rag
   ```

2. **Set up environment variables**
   Copy `.env.example` to `.env` and add your Groq API key:
   ```bash
   cp .env.example .env
   ```

3. **Build and start both services**
   ```bash
   docker compose up --build
   ```

4. **Verify locally**
   - **Frontend UI:** `http://localhost:5173`
   - **Backend Health Check:** `http://localhost:8000/health` → `{"status":"ok","documents_count":3,"chunks_count":93}`

## Local Development (Without Docker)

```bash
# Backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn src.api.main:app --reload --port 8000

# Frontend (in a separate terminal)
cd ui
npm install
npm run dev
```

## Testing

```bash
pytest
```

## License

MIT
