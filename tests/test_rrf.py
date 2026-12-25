import pytest

from src.retrieval.fusion import reciprocal_rank_fusion


def _doc(chunk_id: str, score: float = 0.0) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": f"text for {chunk_id}",
        "metadata": {"section_ref": chunk_id},
        "score": score,
    }


def test_rrf_three_document_math():
    dense = [_doc("D2", 0.91), _doc("D1", 0.85), _doc("D3", 0.72)]
    sparse = [_doc("D1", 14.2), _doc("D3", 9.8)]

    fused = reciprocal_rank_fusion(dense, sparse, k=60, w_dense=1.0, w_sparse=1.0)

    assert [d["chunk_id"] for d in fused] == ["D1", "D3", "D2"]

    by_id = {d["chunk_id"]: d for d in fused}
    assert by_id["D1"]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id["D3"]["rrf_score"] == pytest.approx(1 / 63 + 1 / 62)
    assert by_id["D2"]["rrf_score"] == pytest.approx(1 / 61)

    assert by_id["D1"]["dense_rank"] == 2
    assert by_id["D1"]["sparse_rank"] == 1
    assert by_id["D2"]["sparse_rank"] is None


def test_rrf_empty_inputs():
    assert reciprocal_rank_fusion([], []) == []
    only_sparse = reciprocal_rank_fusion([], [_doc("D1")], k=60)
    assert len(only_sparse) == 1
    assert only_sparse[0]["chunk_id"] == "D1"
    assert only_sparse[0]["rrf_score"] == pytest.approx(1 / 61)


def test_rrf_top_k_limits_output():
    dense = [_doc("D1"), _doc("D2"), _doc("D3")]
    sparse = [_doc("D3"), _doc("D2"), _doc("D1")]
    fused = reciprocal_rank_fusion(dense, sparse, top_k=2)
    assert len(fused) == 2


def test_rrf_custom_weights():
    dense = [_doc("D1")]
    sparse = [_doc("D2")]
    # Weight sparse heavily so D2 wins
    fused = reciprocal_rank_fusion(dense, sparse, k=60, w_dense=0.5, w_sparse=2.0)
    assert [d["chunk_id"] for d in fused] == ["D2", "D1"]


def test_rrf_negative_k_raises():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([], [], k=-1)
