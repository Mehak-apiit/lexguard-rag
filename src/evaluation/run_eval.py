from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.api.routes import _get_graph

DATASET_PATH = Path("data/eval/golden_dataset.json")
OUTPUT_PATH = Path("data/eval/latest_results.json")
MODES = ["baseline", "hybrid", "hybrid_rerank"]


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    if not keywords:
        return False
    lower = answer.lower()
    return any(kw.lower() in lower for kw in keywords)


def run_evaluation() -> dict[str, Any]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Golden dataset not found at {DATASET_PATH}")

    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    graph = _get_graph()
    summary_rows: list[dict[str, Any]] = []

    for mode in MODES:
        print(f"\n--- Evaluating mode: {mode} ---")
        total_latency_ms = 0.0
        answerable_total = 0
        answerable_hits = 0
        unanswerable_total = 0
        abstention_correct = 0
        total_citations = 0

        for item in dataset:
            t0 = time.perf_counter()
            state = graph.invoke(
                {
                    "question": item["question"],
                    "mode": mode,
                    "top_k": 5,
                    "retry_count": 0,
                }
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            total_latency_ms += elapsed_ms

            abstained = bool(state.get("abstained", False))
            answer = state.get("answer", "")
            citations = state.get("citations", [])
            total_citations += len(citations)

            if item.get("unanswerable"):
                unanswerable_total += 1
                if abstained:
                    abstention_correct += 1
            else:
                answerable_total += 1
                if not abstained and _keyword_hit(answer, item.get("expected_keywords", [])):
                    answerable_hits += 1

            print(
                f"  [{item['id']}] abstained={abstained} | "
                f"citations={len(citations)} | {elapsed_ms:.0f}ms"
            )

        n = max(len(dataset), 1)
        row = {
            "mode": mode,
            "questions_count": len(dataset),
            "keyword_hit_rate": round(answerable_hits / max(answerable_total, 1), 3),
            "abstention_accuracy": round(
                abstention_correct / max(unanswerable_total, 1), 3
            ),
            "avg_citations": round(total_citations / n, 2),
            "avg_latency_ms": round(total_latency_ms / n, 1),
        }
        summary_rows.append(row)

    report = {
        "status": "completed",
        "dataset_size": len(dataset),
        "results": summary_rows,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== Ablation Summary ===")
    for r in summary_rows:
        print(
            f"{r['mode']:14s} | HitRate: {r['keyword_hit_rate']:.2f} | "
            f"AbstainAcc: {r['abstention_accuracy']:.2f} | "
            f"AvgCits: {r['avg_citations']:.2f} | "
            f"AvgLatency: {r['avg_latency_ms']:.1f}ms"
        )
    print(f"\nSaved report to {OUTPUT_PATH}")
    return report


if __name__ == "__main__":
    run_evaluation()
