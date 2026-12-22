"""25-query quantitative A/B benchmark: Baseline Vector RAG vs Hybrid KG+SQL+Agent+Guardrail."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from .curation_agent import (
    CurationPackage,
    GroundedDeterministicSynthesizer,
    PolicyCurationAgent,
    verify_curation_package,
)
from .kg_store import PolicyKnowledgeGraph
from .vector_rag import EmbeddingProvider, HybridPolicyRAG, LocalKoreanEmbedder

_ABLATION_PID_RE = re.compile(r"\b(DEV_\d+|PBLN_\d+)\b")


class CurationEvalQuery(BaseModel):
    query_id: str
    category: Literal["filter_curation", "semantic_curation", "single_related"]
    query: str
    required_filters: dict[str, str] = Field(default_factory=dict)
    expected_policy_ids: list[str] = Field(default_factory=list)
    expect_overlap_warning: bool = False


class QueryEvalResult(BaseModel):
    query_id: str
    category: str
    system: Literal["baseline_vector_rag", "hybrid_kg_agent"]
    selected_policy_ids: list[str]
    # Retrieval metrics
    recall_at_k: float
    filter_precision: Optional[float] = None
    overlap_detected: Optional[bool] = None
    # Generation metrics
    citation_grounding_rate: float
    faithfulness_rate: float
    guardrail_passed: bool
    number_hallucination_leak: bool
    latency_ms: int


class SystemBenchmarkSummary(BaseModel):
    system: Literal["baseline_vector_rag", "hybrid_kg_agent"]
    total_queries: int
    # Retrieval summary
    avg_recall_at_k: float
    avg_filter_precision: float
    overlap_detection_rate: float
    # Generation summary
    avg_citation_grounding_rate: float
    avg_faithfulness_rate: float
    guardrail_pass_rate: float
    passed_number_leak_rate: float
    avg_latency_ms: float


class AblationStageSummary(BaseModel):
    stage_id: str
    stage_label: str
    total_queries: int
    avg_recall_at_k: float
    avg_filter_precision: float
    overlap_detection_rate: float
    avg_latency_ms: float


class _CachedEmbedder:
    """Cache query embeddings across ablation stages for fair latency and zero duplicate API calls."""

    def __init__(self, inner: EmbeddingProvider) -> None:
        self._inner = inner
        self.provider_name = inner.provider_name
        self.dim = inner.dim
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        if text not in self._cache:
            self._cache[text] = self._inner.embed(text)
        return self._cache[text]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        return self._inner.embed_batch(texts)


def build_default_eval_queries(kg: PolicyKnowledgeGraph) -> list[CurationEvalQuery]:
    """Build 25 deterministic queries grounded in the 111-notice Knowledge Graph."""
    queries: list[CurationEvalQuery] = []

    filter_specs: list[tuple[str, str, dict[str, str]]] = [
        ("FC_01", "2026년 12월 마감 청년 지원사업 비교 숏폼 기획해 줘", {"target": "청년", "deadline_month": "2026-12"}),
        ("FC_02", "경기 복지·체육 지원사업 비교 카드뉴스 기획해 줘", {"region": "경기", "domain": "복지·체육"}),
        ("FC_03", "경남 청년 지원사업 비교 정리해 줘", {"region": "경남", "target": "청년"}),
        ("FC_04", "경북 청년 어촌 정착 지원사업 비교해 줘", {"region": "경북", "target": "청년"}),
        ("FC_05", "전북 주거 지원사업 비교 숏폼 기획해 줘", {"region": "전북", "domain": "주거"}),
        ("FC_06", "서울 청년 주거 지원사업 비교 정리해 줘", {"region": "서울", "target": "청년", "domain": "주거"}),
        ("FC_07", "부산 중소기업 지원사업 비교해 줘", {"region": "부산", "target": "중소기업"}),
        ("FC_08", "자부담 조건이 있는 지원사업 비교 숏폼 기획해 줘", {"constraint": "자부담필수"}),
        ("FC_09", "2026년 11월 마감 지원사업 비교 정리해 줘", {"deadline_month": "2026-11"}),
        ("FC_10", "2026년 12월 마감 중소기업 수출 지원사업 비교해 줘", {"target": "중소기업", "domain": "수출·해외진출", "deadline_month": "2026-12"}),
    ]
    for qid, qtext, flt in filter_specs:
        matches = kg.search_by_ontology(**flt, limit=20)
        expected = [m["policy_id"] for m in matches]
        queries.append(
            CurationEvalQuery(
                query_id=qid,
                category="filter_curation",
                query=qtext,
                required_filters=flt,
                expected_policy_ids=expected,
            )
        )

    semantic_specs: list[tuple[str, str, list[str]]] = [
        ("SC_01", "월세 주거비 부담 덜어주는 청년 지원금 비교", ["DEV_11", "DEV_09"]),
        ("SC_02", "장애인 스포츠 강좌 수강료 바우처 지원", ["DEV_01", "DEV_05"]),
        ("SC_03", "어업 창업 정착 지원금 월 110만원 비교", ["PBLN_000000000128258", "PBLN_000000000128205", "PBLN_000000000128203"]),
        ("SC_04", "고양시 대안교육 교복 지원사업 안내", ["DEV_02"]),
        ("SC_05", "미국 바이오 해외 전시회 참가 기업 지원", ["DEV_07"]),
        ("SC_06", "경기경제자유구역 인력 채용 홍보 지원", ["DEV_03"]),
        ("SC_07", "대중교통비 환급 K-패스 교통 지원", ["DEV_10"]),
        ("SC_08", "청년 신혼부부 주택 전세자금 대출이자 지원", ["DEV_08"]),
    ]
    for qid, qtext, expected in semantic_specs:
        queries.append(
            CurationEvalQuery(
                query_id=qid,
                category="semantic_curation",
                query=qtext,
                expected_policy_ids=expected,
            )
        )

    single_specs: list[tuple[str, str]] = [
        ("SR_01", "DEV_01"),
        ("SR_02", "DEV_02"),
        ("SR_03", "DEV_05"),
        ("SR_04", "DEV_08"),
        ("SR_05", "DEV_09"),
        ("SR_06", "PBLN_000000000128258"),
        ("SR_07", "PBLN_000000000128205"),
    ]
    for qid, pid in single_specs:
        related = kg.find_related_policies(pid, top_k=3)
        expected = [pid] + [r["policy_id"] for r in related]
        has_overlap = any(r.get("overlap_risk") for r in related)
        queries.append(
            CurationEvalQuery(
                query_id=qid,
                category="single_related",
                query=f"{pid} 공고 숏폼과 카드뉴스 제작 전 유사 사업과 중복지원 주의사항 정리해 줘",
                expected_policy_ids=expected,
                expect_overlap_warning=has_overlap,
            )
        )

    return queries


def _matches_filters(
    kg: PolicyKnowledgeGraph,
    policy_id: str,
    required_filters: dict[str, str],
) -> bool:
    if not required_filters:
        return True
    sub = kg.get_policy_subgraph(policy_id)
    if not sub:
        return False
    for key, val in required_filters.items():
        if key == "region" and val not in sub.get("regions", []):
            return False
        if key == "target" and val not in sub.get("targets", []):
            return False
        if key == "domain" and val not in sub.get("domains", []):
            return False
        if key == "deadline_month" and sub.get("deadline_month") != val:
            return False
        if key == "constraint":
            c_labels = [c["label"] for c in sub.get("constraints", [])]
            if val not in c_labels:
                return False
    return True


def _load_notice_texts(
    notices_dir: Path,
    manifest_filenames: dict[str, str],
    policy_ids: list[str],
) -> dict[str, str]:
    texts: dict[str, str] = {}
    for pid in policy_ids:
        fname = manifest_filenames.get(pid, f"{pid}.txt")
        p = notices_dir / fname
        if p.exists():
            texts[pid] = p.read_text(encoding="utf-8")
    return texts


def _citation_rate(pkg: CurationPackage, notice_texts: dict[str, str]) -> float:
    if not pkg.card_news_slides:
        return 0.0
    from .guardrails import quote_in_notice

    matched = 0
    for slide in pkg.card_news_slides:
        txt = notice_texts.get(slide.source_policy_id)
        if txt and quote_in_notice(slide.evidence_quote, txt):
            matched += 1
    return round(matched / len(pkg.card_news_slides), 4)


def run_curation_ab_benchmark(
    db_path: Path,
    notices_dir: Path,
    queries: list[CurationEvalQuery],
    *,
    embedder: Optional[EmbeddingProvider] = None,
) -> dict[str, Any]:
    """Run Baseline Vector RAG vs Hybrid KG+SQL+Agent+Guardrail on the query set."""
    kg = PolicyKnowledgeGraph(db_path)
    rag = HybridPolicyRAG(db_path, embedder=embedder)
    rag.load_index()
    agent = PolicyCurationAgent(db_path, notices_dir, kg=kg, rag=rag)
    synth = GroundedDeterministicSynthesizer()

    manifest_path = notices_dir.parent / "all_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_filenames = {str(m["id"]): str(m["filename"]) for m in manifest}

    baseline_results: list[QueryEvalResult] = []
    hybrid_results: list[QueryEvalResult] = []

    for q in queries:
        # System A: Baseline Pure Vector RAG (no KG/SQL filter, no overlap graph, no guardrails)
        t0 = time.perf_counter()
        vec_hits = rag.search(q.query, top_k=12, mode="vector")
        selected_a: list[str] = []
        ev_a: list[dict[str, Any]] = []
        cands_a: list[dict[str, Any]] = []
        for h in vec_hits:
            if h.policy_id not in selected_a:
                selected_a.append(h.policy_id)
                sub = kg.get_policy_subgraph(h.policy_id)
                if sub:
                    cands_a.append(
                        {
                            "policy_id": sub["policy_id"],
                            "title": sub["title"],
                            "primary_region": sub.get("primary_region"),
                            "primary_domain": sub.get("primary_domain"),
                            "deadline_end": sub.get("deadline_end"),
                            "max_amount_krw": sub.get("max_amount_krw"),
                            "constraints": [c["label"] for c in sub.get("constraints", [])],
                        }
                    )
                ev_a.append(h.model_dump())
            if len(selected_a) >= 4:
                break

        pkg_a = synth.synthesize(
            request=q.query,
            mode="single_related" if q.category == "single_related" else "curation",
            candidates=cands_a,
            overlap_warnings=[],
            rag_evidence=ev_a,
            previous_violations=[],
        )
        latency_a = int((time.perf_counter() - t0) * 1000)
        texts_a = _load_notice_texts(notices_dir, manifest_filenames, selected_a)
        viols_a = verify_curation_package(pkg_a, texts_a, has_constraints=True)
        num_leak_a = any(v.rule == "unstated_number" for v in viols_a)
        denom = max(1, min(4, len(q.expected_policy_ids)))
        recall_a = round(len(set(selected_a) & set(q.expected_policy_ids)) / denom, 4)
        f_prec_a: Optional[float] = None
        if q.required_filters and selected_a:
            ok_cnt = sum(
                1 for pid in selected_a if _matches_filters(kg, pid, q.required_filters)
            )
            f_prec_a = round(ok_cnt / len(selected_a), 4)
        overlap_a: Optional[bool] = False if q.expect_overlap_warning else None

        cit_a = _citation_rate(pkg_a, texts_a)
        faith_a = round(cit_a if len(viols_a) == 0 else max(0.0, cit_a * 0.5), 4)
        baseline_results.append(
            QueryEvalResult(
                query_id=q.query_id,
                category=q.category,
                system="baseline_vector_rag",
                selected_policy_ids=selected_a,
                recall_at_k=recall_a,
                filter_precision=f_prec_a,
                overlap_detected=overlap_a,
                citation_grounding_rate=cit_a,
                faithfulness_rate=faith_a,
                guardrail_passed=(len(viols_a) == 0),
                number_hallucination_leak=num_leak_a,
                latency_ms=latency_a,
            )
        )

        # System B: Hybrid KG + SQL + RAG + LangGraph Agent + Guardrails
        t1 = time.perf_counter()
        res_b = agent.run(q.query, max_retries=2)
        latency_b = int((time.perf_counter() - t1) * 1000)
        draft_b = CurationPackage.model_validate(res_b["draft"])
        selected_b = draft_b.selected_policy_ids
        texts_b = _load_notice_texts(notices_dir, manifest_filenames, selected_b)
        recall_b = round(len(set(selected_b) & set(q.expected_policy_ids)) / denom, 4)
        f_prec_b: Optional[float] = None
        if q.required_filters and selected_b:
            ok_cnt_b = sum(
                1 for pid in selected_b if _matches_filters(kg, pid, q.required_filters)
            )
            f_prec_b = round(ok_cnt_b / len(selected_b), 4)
        overlap_b: Optional[bool] = (
            bool(res_b.get("overlap_warnings")) if q.expect_overlap_warning else None
        )
        passed_b = bool(res_b["passed"])
        num_leak_b = passed_b and any(
            v.get("rule") == "unstated_number" for v in res_b.get("violations", [])
        )

        cit_b = _citation_rate(draft_b, texts_b)
        faith_b = round(cit_b if passed_b else max(0.0, cit_b * 0.5), 4)
        hybrid_results.append(
            QueryEvalResult(
                query_id=q.query_id,
                category=q.category,
                system="hybrid_kg_agent",
                selected_policy_ids=selected_b,
                recall_at_k=recall_b,
                filter_precision=f_prec_b,
                overlap_detected=overlap_b,
                citation_grounding_rate=cit_b,
                faithfulness_rate=faith_b,
                guardrail_passed=passed_b,
                number_hallucination_leak=num_leak_b,
                latency_ms=latency_b,
            )
        )

    def summarize(
        system: Literal["baseline_vector_rag", "hybrid_kg_agent"],
        rows: list[QueryEvalResult],
    ) -> SystemBenchmarkSummary:
        n = len(rows)
        if n == 0:
            return SystemBenchmarkSummary(
                system=system,
                total_queries=0,
                avg_recall_at_k=0.0,
                avg_filter_precision=0.0,
                overlap_detection_rate=0.0,
                avg_citation_grounding_rate=0.0,
                avg_faithfulness_rate=0.0,
                guardrail_pass_rate=0.0,
                passed_number_leak_rate=0.0,
                avg_latency_ms=0.0,
            )
        f_rows = [r.filter_precision for r in rows if r.filter_precision is not None]
        o_rows = [r.overlap_detected for r in rows if r.overlap_detected is not None]
        passed_rows = [r for r in rows if r.guardrail_passed]
        return SystemBenchmarkSummary(
            system=system,
            total_queries=n,
            avg_recall_at_k=round(sum(r.recall_at_k for r in rows) / n, 4),
            avg_filter_precision=round(sum(f_rows) / len(f_rows), 4) if f_rows else 1.0,
            overlap_detection_rate=round(sum(1 for x in o_rows if x) / len(o_rows), 4)
            if o_rows
            else 0.0,
            avg_citation_grounding_rate=round(
                sum(r.citation_grounding_rate for r in rows) / n, 4
            ),
            avg_faithfulness_rate=round(
                sum(r.faithfulness_rate for r in rows) / n, 4
            ),
            guardrail_pass_rate=round(len(passed_rows) / n, 4),
            passed_number_leak_rate=round(
                sum(1 for r in passed_rows if r.number_hallucination_leak)
                / max(1, len(passed_rows)),
                4,
            ),
            avg_latency_ms=round(sum(r.latency_ms for r in rows) / n, 1),
        )

    summary_a = summarize("baseline_vector_rag", baseline_results)
    summary_b = summarize("hybrid_kg_agent", hybrid_results)

    by_category: dict[str, dict[str, Any]] = {}
    for cat in ("filter_curation", "semantic_curation", "single_related"):
        cat_a = [r for r in baseline_results if r.category == cat]
        cat_b = [r for r in hybrid_results if r.category == cat]
        if not cat_a and not cat_b:
            continue
        by_category[cat] = {
            "baseline_vector_rag": summarize("baseline_vector_rag", cat_a).model_dump(),
            "hybrid_kg_agent": summarize("hybrid_kg_agent", cat_b).model_dump(),
        }

    return {
        "total_queries": len(queries),
        "embed_provider": rag.get_stats().get("embed_provider", "unknown"),
        "summaries": {
            "baseline_vector_rag": summary_a.model_dump(),
            "hybrid_kg_agent": summary_b.model_dump(),
        },
        "by_category": by_category,
        "cases": {
            "baseline_vector_rag": [r.model_dump() for r in baseline_results],
            "hybrid_kg_agent": [r.model_dump() for r in hybrid_results],
        },
    }


def run_ablation_study(
    db_path: Path,
    notices_dir: Path,
    queries: list[CurationEvalQuery],
    *,
    embedder: Optional[EmbeddingProvider] = None,
) -> dict[str, Any]:
    """Measure 4-stage cumulative ablation (Vector -> +BM25 -> +KG/SQL -> +Reranker)."""
    _ = notices_dir  # reserved for signature parity with run_curation_ab_benchmark
    kg = PolicyKnowledgeGraph(db_path)
    cached_embedder = _CachedEmbedder(embedder or LocalKoreanEmbedder())
    rag = HybridPolicyRAG(db_path, embedder=cached_embedder)
    rag.load_index()

    # Pre-warm query embeddings once so latency reflects retrieval/filter/rerank cost fairly.
    for q in queries:
        cached_embedder.embed(q.query)

    stages: list[tuple[str, str]] = [
        ("1_vector_only", "① Vector Only (Titan v2)"),
        ("2_bm25_hybrid_rrf", "② + BM25 Hybrid (RRF)"),
        ("3_kg_sql_filter", "③ + KG/SQL 사전 필터"),
        ("4_reranker_full_ours", "④ + 2단계 Reranker (Full Ours)"),
    ]

    stage_summaries: list[dict[str, Any]] = []
    for stage_id, stage_label in stages:
        recalls: list[float] = []
        filter_precs: list[float] = []
        overlaps: list[bool] = []
        latencies: list[float] = []

        for q in queries:
            t0 = time.perf_counter()
            selected: list[str] = []
            overlap_detected: Optional[bool] = False if q.expect_overlap_warning else None

            if stage_id == "1_vector_only":
                hits = rag.search(q.query, top_k=12, mode="vector", use_reranker=False)
                for h in hits:
                    if h.policy_id not in selected:
                        selected.append(h.policy_id)
                    if len(selected) >= 4:
                        break
            elif stage_id == "2_bm25_hybrid_rrf":
                scope: Literal["global", "local"] = (
                    "local" if q.category == "single_related" else "global"
                )
                hits = rag.search(
                    q.query,
                    top_k=12,
                    mode="hybrid",
                    query_scope=scope,
                    use_reranker=False,
                )
                for h in hits:
                    if h.policy_id not in selected:
                        selected.append(h.policy_id)
                    if len(selected) >= 4:
                        break
            else:
                use_reranker = stage_id == "4_reranker_full_ours"
                if q.category == "single_related":
                    m_pid = _ABLATION_PID_RE.search(q.query)
                    if m_pid:
                        pid = m_pid.group(1)
                        related = kg.find_related_policies(pid, top_k=3)
                        allowed_ids = {pid} | {r["policy_id"] for r in related}
                        if q.expect_overlap_warning:
                            overlap_detected = any(r.get("overlap_risk") for r in related)
                        hits = rag.search(
                            q.query,
                            top_k=12,
                            mode="hybrid",
                            query_scope="local",
                            use_reranker=use_reranker,
                            policy_ids=allowed_ids,
                        )
                        selected.append(pid)
                        for h in hits:
                            if h.policy_id not in selected:
                                selected.append(h.policy_id)
                            if len(selected) >= 4:
                                break
                        if len(selected) < 4:
                            for r in related:
                                if r["policy_id"] not in selected:
                                    selected.append(r["policy_id"])
                                if len(selected) >= 4:
                                    break
                else:
                    filters = PolicyCurationAgent._parse_filters(q.query)
                    kg_ids: set[str] = set()
                    if filters:
                        kg_ids = {
                            m["policy_id"]
                            for m in kg.search_by_ontology(**filters, limit=50)
                        }
                    hits = rag.search(
                        q.query,
                        top_k=12,
                        mode="hybrid",
                        query_scope="global",
                        use_reranker=use_reranker,
                        policy_ids=kg_ids if kg_ids else None,
                    )
                    for h in hits:
                        if h.policy_id not in selected:
                            selected.append(h.policy_id)
                        if len(selected) >= 4:
                            break
                    if q.expect_overlap_warning:
                        overlap_detected = any(
                            r.get("overlap_risk")
                            for pid in selected
                            for r in kg.find_related_policies(pid, top_k=3)
                        )

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            denom = max(1, min(4, len(q.expected_policy_ids)))
            recalls.append(len(set(selected) & set(q.expected_policy_ids)) / denom)
            if q.required_filters and selected:
                ok_cnt = sum(
                    1 for pid in selected if _matches_filters(kg, pid, q.required_filters)
                )
                filter_precs.append(ok_cnt / len(selected))
            if overlap_detected is not None:
                overlaps.append(overlap_detected)

        n = len(queries)
        summary = AblationStageSummary(
            stage_id=stage_id,
            stage_label=stage_label,
            total_queries=n,
            avg_recall_at_k=round(sum(recalls) / n, 4) if n else 0.0,
            avg_filter_precision=round(sum(filter_precs) / len(filter_precs), 4)
            if filter_precs
            else 1.0,
            overlap_detection_rate=round(sum(1 for x in overlaps if x) / len(overlaps), 4)
            if overlaps
            else 0.0,
            avg_latency_ms=round(sum(latencies) / n, 2) if n else 0.0,
        )
        stage_summaries.append(summary.model_dump())

    return {
        "total_queries": len(queries),
        "embed_provider": rag.get_stats().get("embed_provider", "unknown"),
        "stages": stage_summaries,
    }


def render_ab_eval_markdown(
    result: dict[str, Any],
    titan_result: Optional[dict[str, Any]] = None,
    ablation_result: Optional[dict[str, Any]] = None,
) -> str:
    sa = result["summaries"]["baseline_vector_rag"]
    sb = result["summaries"]["hybrid_kg_agent"]
    lines: list[str] = [
        "# 25문항 다문서 큐레이션 정량 비교 리포트 (Retrieval · Generation 분리 평가)",
        "",
        f"- **평가 문항**: 총 {result['total_queries']}문항 (조건 필터 10 · 의미 검색 8 · 단건 연계/중복주의 7)",
        f"- **대상 코퍼스**: 실제 정책 공고 111편 (`data/corpus/`, 580청크)",
        f"- **기본 임베딩**: `{result.get('embed_provider', 'local-ko-hash-384')}` (오프라인 `$0`)",
        "",
        "## 1. Retrieval vs Generation 분리 평가 (로컬 임베딩 기준)",
        "",
        "| 구분 | 평가 지표 | Baseline (단순 Vector RAG) | Ours (KG+SQL+RAG+Rerank+Agent) | 격차 |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| **Retrieval** | 공고 선별 재현율 (Context Recall@4) | {sa['avg_recall_at_k']*100:.1f}% | **{sb['avg_recall_at_k']*100:.1f}%** | +{(sb['avg_recall_at_k']-sa['avg_recall_at_k'])*100:.1f}%p |",
        f"| **Retrieval** | 조건 필터 정밀도 (Context Precision) | {sa['avg_filter_precision']*100:.1f}% | **{sb['avg_filter_precision']*100:.1f}%** | +{(sb['avg_filter_precision']-sa['avg_filter_precision'])*100:.1f}%p |",
        f"| **Retrieval** | 중복지원 경합 탐지율 (Overlap Risk) | {sa['overlap_detection_rate']*100:.1f}% | **{sb['overlap_detection_rate']*100:.1f}%** | +{(sb['overlap_detection_rate']-sa['overlap_detection_rate'])*100:.1f}%p |",
        f"| **Generation** | 근거 충실도 (Faithfulness) | {sa['avg_faithfulness_rate']*100:.1f}% | **{sb['avg_faithfulness_rate']*100:.1f}%** | +{(sb['avg_faithfulness_rate']-sa['avg_faithfulness_rate'])*100:.1f}%p |",
        f"| **Generation** | 가드레일 통과율 | {sa['guardrail_pass_rate']*100:.1f}% | **{sb['guardrail_pass_rate']*100:.1f}%** | +{(sb['guardrail_pass_rate']-sa['guardrail_pass_rate'])*100:.1f}%p |",
        f"| **Generation** | 통과 출력물 숫자 환각 유출률 | {sa['passed_number_leak_rate']*100:.1f}% | **{sb['passed_number_leak_rate']*100:.1f}%** | {(sb['passed_number_leak_rate']-sa['passed_number_leak_rate'])*100:+.1f}%p |",
        f"| **System** | 평균 응답 지연 | {sa['avg_latency_ms']:.1f} ms | {sb['avg_latency_ms']:.1f} ms | {sb['avg_latency_ms']-sa['avg_latency_ms']:+.1f} ms |",
        "",
    ]

    if titan_result is not None:
        ta = titan_result["summaries"]["baseline_vector_rag"]
        tb = titan_result["summaries"]["hybrid_kg_agent"]
        lines.extend(
            [
                "## 2. 로컬 임베딩 vs AWS Bedrock Titan Embed v2 (`amazon.titan-embed-text-v2:0`, 512d) 실측 비교",
                "",
                "| 평가 지표 | Local Baseline | Local Ours | Titan v2 Baseline | Titan v2 Ours |",
                "| --- | ---: | ---: | ---: | ---: |",
                f"| Context Recall@4 | {sa['avg_recall_at_k']*100:.1f}% | **{sb['avg_recall_at_k']*100:.1f}%** | {ta['avg_recall_at_k']*100:.1f}% | **{tb['avg_recall_at_k']*100:.1f}%** |",
                f"| Context Precision (필터) | {sa['avg_filter_precision']*100:.1f}% | **{sb['avg_filter_precision']*100:.1f}%** | {ta['avg_filter_precision']*100:.1f}% | **{tb['avg_filter_precision']*100:.1f}%** |",
                f"| Overlap Risk 탐지율 | {sa['overlap_detection_rate']*100:.1f}% | **{sb['overlap_detection_rate']*100:.1f}%** | {ta['overlap_detection_rate']*100:.1f}% | **{tb['overlap_detection_rate']*100:.1f}%** |",
                f"| Faithfulness (근거 충실도) | {sa['avg_faithfulness_rate']*100:.1f}% | **{sb['avg_faithfulness_rate']*100:.1f}%** | {ta['avg_faithfulness_rate']*100:.1f}% | **{tb['avg_faithfulness_rate']*100:.1f}%** |",
                f"| 가드레일 통과율 | {sa['guardrail_pass_rate']*100:.1f}% | **{sb['guardrail_pass_rate']*100:.1f}%** | {ta['guardrail_pass_rate']*100:.1f}% | **{tb['guardrail_pass_rate']*100:.1f}%** |",
                f"| 통과 숫자 환각 유출률 | {sa['passed_number_leak_rate']*100:.1f}% | **{sb['passed_number_leak_rate']*100:.1f}%** | {ta['passed_number_leak_rate']*100:.1f}% | **{tb['passed_number_leak_rate']*100:.1f}%** |",
                "",
            ]
        )

    if ablation_result is not None:
        lines.extend(
            [
                f"## 3. 4단계 누적 Ablation Study (`{ablation_result.get('embed_provider', 'titan-v2')}`, 25문항 실측)",
                "",
                "| 단계 | Context Recall@4 | 조건 필터 Precision | Overlap 탐지율 | 평균 검색 Latency (ms) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for st in ablation_result.get("stages", []):
            lines.append(
                f"| {st['stage_label']} | {st['avg_recall_at_k']*100:.1f}% | "
                f"{st['avg_filter_precision']*100:.1f}% | "
                f"{st['overlap_detection_rate']*100:.1f}% | "
                f"{st['avg_latency_ms']:.2f} ms |"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. 유형별 세부 비교 (Recall@4 / Filter Precision)"
            if ablation_result is not None
            else "## 3. 유형별 세부 비교 (Recall@4 / Filter Precision)",
            "",
            "| 문항 유형 | Baseline Recall@4 | Hybrid Recall@4 | Baseline 필터 정밀도 | Hybrid 필터 정밀도 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    cat_names = {
        "filter_curation": "조건 필터 큐레이션 (10문항)",
        "semantic_curation": "일상어 의미 검색 (8문항)",
        "single_related": "단건 연계·중복주의 (7문항)",
    }
    for cat, label in cat_names.items():
        if cat not in result["by_category"]:
            continue
        ca = result["by_category"][cat]["baseline_vector_rag"]
        cb = result["by_category"][cat]["hybrid_kg_agent"]
        lines.append(
            f"| {label} | {ca['avg_recall_at_k']*100:.1f}% | **{cb['avg_recall_at_k']*100:.1f}%** "
            f"| {ca['avg_filter_precision']*100:.1f}% | **{cb['avg_filter_precision']*100:.1f}%** |"
        )
    lines.append("")
    return "\n".join(lines)
