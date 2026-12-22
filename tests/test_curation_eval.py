"""Offline unit tests for 25-query A/B benchmark (Baseline Vector RAG vs Hybrid KG+Agent)."""

from __future__ import annotations

from pathlib import Path

from src.curation_eval import (
    build_default_eval_queries,
    render_ab_eval_markdown,
    run_ablation_study,
    run_curation_ab_benchmark,
)
from src.kg_store import PolicyKnowledgeGraph
from src.vector_rag import HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def _prepare_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "eval_ab.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    return db_path


def test_eval_set_has_25_valid_queries_grounded_in_corpus(tmp_path: Path) -> None:
    db_path = _prepare_db(tmp_path)
    kg = PolicyKnowledgeGraph(db_path)
    queries = build_default_eval_queries(kg)

    assert len(queries) == 25
    cats = [q.category for q in queries]
    assert cats.count("filter_curation") == 10
    assert cats.count("semantic_curation") == 8
    assert cats.count("single_related") == 7
    assert all(len(q.expected_policy_ids) >= 1 for q in queries)


def test_ab_benchmark_hybrid_agent_beats_baseline_on_filters_and_overlap(tmp_path: Path) -> None:
    db_path = _prepare_db(tmp_path)
    kg = PolicyKnowledgeGraph(db_path)
    queries = build_default_eval_queries(kg)
    result = run_curation_ab_benchmark(db_path, NOTICES_DIR, queries)

    sa = result["summaries"]["baseline_vector_rag"]
    sb = result["summaries"]["hybrid_kg_agent"]

    assert sb["avg_recall_at_k"] > sa["avg_recall_at_k"]
    assert sb["avg_filter_precision"] > sa["avg_filter_precision"]
    assert sb["overlap_detection_rate"] > sa["overlap_detection_rate"]
    assert sb["passed_number_leak_rate"] == 0.0
    assert sb["guardrail_pass_rate"] >= 0.90


def test_filter_curation_queries_enforce_strict_constraints(tmp_path: Path) -> None:
    db_path = _prepare_db(tmp_path)
    kg = PolicyKnowledgeGraph(db_path)
    queries = [q for q in build_default_eval_queries(kg) if q.category == "filter_curation"]
    result = run_curation_ab_benchmark(db_path, NOTICES_DIR, queries)

    sb = result["summaries"]["hybrid_kg_agent"]
    assert sb["avg_filter_precision"] >= 0.90


def test_render_ab_eval_markdown_contains_comparison_tables(tmp_path: Path) -> None:
    db_path = _prepare_db(tmp_path)
    kg = PolicyKnowledgeGraph(db_path)
    queries = build_default_eval_queries(kg)[:6]
    result = run_curation_ab_benchmark(db_path, NOTICES_DIR, queries)
    md = render_ab_eval_markdown(result)

    assert "Baseline (단순 Vector RAG)" in md
    assert "Ours (KG+SQL+RAG+Rerank+Agent)" in md
    assert "Retrieval" in md
    assert "Generation" in md
    assert "Faithfulness" in md
    assert result["summaries"]["hybrid_kg_agent"]["avg_faithfulness_rate"] >= 0.80
    assert "중복지원 경합 탐지율" in md


def test_ablation_study_runs_four_stages_and_renders_markdown(tmp_path: Path) -> None:
    db_path = _prepare_db(tmp_path)
    kg = PolicyKnowledgeGraph(db_path)
    queries = build_default_eval_queries(kg)[:8]
    ablation = run_ablation_study(db_path, NOTICES_DIR, queries)

    assert len(ablation["stages"]) == 4
    stage_ids = [s["stage_id"] for s in ablation["stages"]]
    assert stage_ids == [
        "1_vector_only",
        "2_bm25_hybrid_rrf",
        "3_kg_sql_filter",
        "4_reranker_full_ours",
    ]
    assert ablation["stages"][-1]["avg_filter_precision"] >= ablation["stages"][0]["avg_filter_precision"]

    result = run_curation_ab_benchmark(db_path, NOTICES_DIR, queries[:4])
    md = render_ab_eval_markdown(result, ablation_result=ablation)
    assert "4단계 누적 Ablation Study" in md
    assert "Vector Only" in md
    assert "2단계 Reranker" in md
