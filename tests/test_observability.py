"""Offline unit tests for OpenTelemetry (OTLP) and Langfuse trace export adapter."""

from __future__ import annotations

import json
from pathlib import Path

from src.curation_agent import PolicyCurationAgent
from src.kg_store import PolicyKnowledgeGraph
from src.observability import export_agent_trace_to_otel, export_sqlite_spans_to_langfuse
from src.vector_rag import HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def test_export_agent_trace_to_otel_structure(tmp_path: Path) -> None:
    db_path = tmp_path / "obs.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    agent = PolicyCurationAgent(db_path, NOTICES_DIR, kg=kg, rag=rag)

    res = agent.run("2026년 12월 마감 청년 지원사업 비교 숏폼 기획해 줘")
    otel = export_agent_trace_to_otel(res)

    assert "resourceSpans" in otel
    spans = otel["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 1 + len(res["trace"])
    root_span = spans[0]
    assert len(root_span["traceId"]) == 32
    assert root_span["status"]["code"] == 1
    assert json.dumps(otel, ensure_ascii=False)


def test_export_sqlite_spans_to_langfuse_from_eval_db() -> None:
    eval_db = ROOT / "data" / "eval_live.db"
    if not eval_db.exists():
        eval_db = ROOT / "data" / "eval.db"
    out = export_sqlite_spans_to_langfuse(eval_db, limit_traces=5)
    assert len(out["traces"]) > 0
    assert len(out["observations"]) > 0
    sample_obs = out["observations"][0]
    assert "traceId" in sample_obs
    assert "usage" in sample_obs
    assert json.dumps(out, ensure_ascii=False)
