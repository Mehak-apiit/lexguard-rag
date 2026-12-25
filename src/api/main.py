from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import router

app = FastAPI(
    title="LexGuard RAG API",
    description="Hybrid Legal & Financial Compliance Engine (BM25 + Dense + RRF + Reranker + LangGraph)",
    version="1.0.0",
)

# CORS enabled for React / Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "LexGuard RAG API",
        "docs": "/docs",
    }
