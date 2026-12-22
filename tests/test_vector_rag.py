"""Offline unit tests for HybridPolicyRAG (Vector + BM25 + KG/SQL filter + Bedrock mock)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.kg_store import PolicyKnowledgeGraph
from src.vector_rag import BedrockTitanEmbedder, HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def _build_kg_and_rag(tmp_path: Path) -> tuple[Path, HybridPolicyRAG]:
    db_path = tmp_path / "rag_test.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    return db_path, rag


def test_build_and_reload_rag_index_111_corpus(tmp_path: Path) -> None:
    db_path, rag = _build_kg_and_rag(tmp_path)
    stats = rag.get_stats()
    assert stats["policies"] == 111
    assert stats["chunks"] > 500
    assert stats["embed_provider"] == "local-ko-hash-384"

    reloaded = HybridPolicyRAG(db_path)
    loaded_count = reloaded.load_index()
    assert loaded_count == stats["chunks"]


def test_hybrid_search_returns_relevant_policy_chunks(tmp_path: Path) -> None:
    _, rag = _build_kg_and_rag(tmp_path)
    hits = rag.search("청년 어촌 정착 지원금 월 110만원", top_k=5, mode="hybrid")
    assert len(hits) == 5
    hit_ids = {h.policy_id for h in hits}
    assert "PBLN_000000000128258" in hit_ids
    assert all(h.score > 0 for h in hits)
    assert any(h.vector_score > 0 and h.bm25_score > 0 for h in hits)


def test_hybrid_search_with_ontology_and_deadline_filter(tmp_path: Path) -> None:
    _, rag = _build_kg_and_rag(tmp_path)
    hits = rag.search(
        "스포츠 강좌 이용권",
        top_k=5,
        mode="hybrid",
        region="경기",
        domain="복지·체육",
    )
    assert len(hits) > 0
    assert all(h.primary_region == "경기" for h in hits)
    assert any(h.policy_id == "DEV_01" for h in hits)


def test_vector_vs_bm25_vs_hybrid_modes(tmp_path: Path) -> None:
    _, rag = _build_kg_and_rag(tmp_path)
    query = "월세 주거비 부담 완화 청년"
    for mode in ("vector", "bm25", "hybrid"):
        hits = rag.search(query, top_k=3, mode=mode)  # type: ignore[arg-type]
        assert len(hits) == 3
        assert hits[0].score >= hits[1].score >= hits[2].score


def test_bedrock_titan_embedder_mock_invocation() -> None:
    captured: dict[str, Any] = {}

    class _FakeBedrockClient:
        def invoke_model(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            vec = [0.6, 0.8] + [0.0] * 510
            return {"body": io.BytesIO(json.dumps({"embedding": vec}).encode("utf-8"))}

    embedder = BedrockTitanEmbedder(dim=512, client=_FakeBedrockClient())
    vec = embedder.embed("청년 월세 지원")
    assert captured["modelId"] == "amazon.titan-embed-text-v2:0"
    body = json.loads(captured["body"])
    assert body["dimensions"] == 512
    assert body["normalize"] is True
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)


def test_global_vs_local_routing_and_reranker(tmp_path: Path) -> None:
    _, rag = _build_kg_and_rag(tmp_path)
    global_hits = rag.search(
        "청년 주거비 지원사업 비교",
        top_k=4,
        mode="hybrid",
        query_scope="global",
        use_reranker=True,
    )
    local_hits = rag.search(
        "월 11만원 바우처 자부담 예시",
        top_k=4,
        mode="hybrid",
        query_scope="local",
        use_reranker=True,
    )
    assert len(global_hits) == 4
    assert len(local_hits) == 4
    assert global_hits[0].score >= global_hits[-1].score
    assert local_hits[0].score >= local_hits[-1].score
    assert any(h.policy_id == "DEV_01" for h in local_hits)
