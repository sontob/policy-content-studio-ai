"""Offline unit tests for LangGraph PolicyCurationAgent and cross-policy guardrails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from src.curation_agent import (
    BedrockCurationSynthesizer,
    CardSlide,
    CurationPackage,
    GroundedDeterministicSynthesizer,
    PolicyCurationAgent,
)
from src.db import EvalDatabase
from src.kg_store import PolicyKnowledgeGraph
from src.vector_rag import HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def _build_agent(tmp_path: Path, synthesizer: Any = None) -> PolicyCurationAgent:
    db_path = tmp_path / "agent_test.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    return PolicyCurationAgent(
        db_path,
        NOTICES_DIR,
        kg=kg,
        rag=rag,
        synthesizer=synthesizer,
    )


def test_curation_mode_end_to_end_passes_guardrails(tmp_path: Path) -> None:
    agent = _build_agent(tmp_path)
    res = agent.run("2026년 12월 마감 청년 지원사업 비교 숏폼과 카드뉴스 기획해 줘")

    assert res["mode"] == "curation"
    assert res["passed"] is True
    assert res["violations"] == []
    assert res["attempt"] == 1
    draft = res["draft"]
    assert len(draft["selected_policy_ids"]) >= 2
    assert len(draft["shorts_script"]) >= 10
    assert len(draft["card_news_slides"]) >= 2
    trace_nodes = [t["node"] for t in res["trace"]]
    assert trace_nodes == [
        "route_and_parse",
        "gather_kg_sql_tools",
        "gather_rag_evidence",
        "synthesize_package",
        "verify_guardrails",
    ]


def test_single_related_mode_detects_overlap_risk(tmp_path: Path) -> None:
    agent = _build_agent(tmp_path)
    res = agent.run("DEV_01 공고 숏폼과 카드뉴스 제작 전 유사 사업과 중복지원 주의사항 정리해 줘")

    assert res["mode"] == "single_related"
    assert res["target_policy_id"] == "DEV_01"
    assert res["passed"] is True
    assert len(res["overlap_warnings"]) > 0
    selected = set(res["draft"]["selected_policy_ids"])
    assert "DEV_01" in selected
    assert "DEV_02" in selected or "DEV_05" in selected


def test_guardrail_blocks_hallucinated_number_and_recovers_on_retry(tmp_path: Path) -> None:
    class _FlakySynthesizer:
        def __init__(self) -> None:
            self.calls = 0
            self._inner = GroundedDeterministicSynthesizer()

        def synthesize(
            self,
            *,
            request: str,
            mode: Literal["curation", "single_related"],
            candidates: list[dict[str, Any]],
            overlap_warnings: list[dict[str, Any]],
            rag_evidence: list[dict[str, Any]],
            previous_violations: list[dict[str, Any]],
        ) -> CurationPackage:
            self.calls += 1
            pkg = self._inner.synthesize(
                request=request,
                mode=mode,
                candidates=candidates,
                overlap_warnings=overlap_warnings,
                rag_evidence=rag_evidence,
                previous_violations=previous_violations,
            )
            if self.calls == 1:
                pkg.shorts_script += " 추가로 9999만원 보너스를 지급합니다."
            return pkg

    synth = _FlakySynthesizer()
    agent = _build_agent(tmp_path, synthesizer=synth)
    res = agent.run("2026년 12월 마감 청년 지원사업 비교 숏폼 기획해 줘", max_retries=2)

    assert synth.calls == 2
    assert res["attempt"] == 2
    assert res["passed"] is True
    assert res["violations"] == []


def test_guardrail_fails_closed_after_max_retries(tmp_path: Path) -> None:
    class _AlwaysHallucinatingSynthesizer:
        def __init__(self) -> None:
            self._inner = GroundedDeterministicSynthesizer()

        def synthesize(
            self,
            *,
            request: str,
            mode: Literal["curation", "single_related"],
            candidates: list[dict[str, Any]],
            overlap_warnings: list[dict[str, Any]],
            rag_evidence: list[dict[str, Any]],
            previous_violations: list[dict[str, Any]],
        ) -> CurationPackage:
            pkg = self._inner.synthesize(
                request=request,
                mode=mode,
                candidates=candidates,
                overlap_warnings=overlap_warnings,
                rag_evidence=rag_evidence,
                previous_violations=previous_violations,
            )
            pkg.shorts_script += " 무조건 9999만원 지원!"
            return pkg

    agent = _build_agent(tmp_path, synthesizer=_AlwaysHallucinatingSynthesizer())
    res = agent.run("2026년 12월 마감 청년 지원사업 비교 숏폼 기획해 줘", max_retries=2)

    assert res["passed"] is False
    assert res["attempt"] == 3
    rules = {v["rule"] for v in res["violations"]}
    assert "unstated_number" in rules


def test_bedrock_synthesizer_mock_invocation() -> None:
    captured: dict[str, Any] = {}
    sample_pkg = CurationPackage(
        mode="curation",
        theme_title="청년 주거 지원 비교",
        selected_policy_ids=["DEV_09"],
        shorts_script="서울시 청년월세지원 사업을 원문 근거와 함께 안내합니다.",
        card_news_slides=[
            CardSlide(
                slide_no=1,
                title="서울시 청년월세지원",
                bullets=["서울 청년 대상 주거비 지원"],
                source_policy_id="DEV_09",
                evidence_quote="청년의 주거비 부담 완화를 위해",
            )
        ],
        overlap_notice=None,
        citations=[],
    )

    class _FakeBedrock:
        def converse(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "output": {
                    "message": {
                        "content": [{"text": sample_pkg.model_dump_json()}]
                    }
                }
            }

    synth = BedrockCurationSynthesizer(client=_FakeBedrock())
    out = synth.synthesize(
        request="청년 주거 지원",
        mode="curation",
        candidates=[{"policy_id": "DEV_09", "title": "서울시 청년월세지원"}],
        overlap_warnings=[],
        rag_evidence=[],
        previous_violations=[],
    )
    assert captured["modelId"] == "apac.amazon.nova-pro-v1:0"
    assert out.selected_policy_ids == ["DEV_09"]


def test_curation_agent_enqueues_hitl_review_queue_in_sqlite(tmp_path: Path) -> None:
    agent = _build_agent(tmp_path)
    res = agent.run("DEV_09 공고 숏폼과 카드뉴스 제작 전 유사 사업과 중복지원 주의사항 정리해 줘")

    assert res["passed"] is True
    assert res["needs_hitl_review"] is True
    assert len(res["hitl_reasons"]) >= 1
    queue = EvalDatabase(agent.db_path).list_hitl_queue(status="pending")
    assert len(queue) >= 1
    assert queue[0]["policy_id"] == "DEV_09"
    assert queue[0]["reasons"]


def test_curation_agent_escalates_to_sonnet_after_two_retries(tmp_path: Path) -> None:
    class _FailingLightSynth:
        model_id = "au.anthropic.claude-haiku-4-5-20251001-v1:0"

        def __init__(self) -> None:
            self.calls = 0
            self._inner = GroundedDeterministicSynthesizer()

        def synthesize(
            self,
            *,
            request: str,
            mode: Literal["curation", "single_related"],
            candidates: list[dict[str, Any]],
            overlap_warnings: list[dict[str, Any]],
            rag_evidence: list[dict[str, Any]],
            previous_violations: list[dict[str, Any]],
        ) -> CurationPackage:
            self.calls += 1
            pkg = self._inner.synthesize(
                request=request,
                mode=mode,
                candidates=candidates,
                overlap_warnings=overlap_warnings,
                rag_evidence=rag_evidence,
                previous_violations=previous_violations,
            )
            pkg.shorts_script += " 추가로 9999만원 지급!"
            return pkg

    class _StrongSonnetSynth:
        model_id = "au.anthropic.claude-sonnet-4-6"

        def __init__(self) -> None:
            self.calls = 0
            self._inner = GroundedDeterministicSynthesizer()

        def synthesize(
            self,
            *,
            request: str,
            mode: Literal["curation", "single_related"],
            candidates: list[dict[str, Any]],
            overlap_warnings: list[dict[str, Any]],
            rag_evidence: list[dict[str, Any]],
            previous_violations: list[dict[str, Any]],
        ) -> CurationPackage:
            self.calls += 1
            return self._inner.synthesize(
                request=request,
                mode=mode,
                candidates=candidates,
                overlap_warnings=overlap_warnings,
                rag_evidence=rag_evidence,
                previous_violations=previous_violations,
            )

    light = _FailingLightSynth()
    sonnet = _StrongSonnetSynth()
    db_path = tmp_path / "agent_esc.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    agent = PolicyCurationAgent(
        db_path,
        NOTICES_DIR,
        kg=kg,
        rag=rag,
        synthesizer=light,
        escalation_synthesizer=sonnet,
        escalation_model_id="au.anthropic.claude-sonnet-4-6",
    )

    res = agent.run("2026년 12월 마감 청년 지원사업 비교 숏폼 기획해 줘", max_retries=2)
    assert light.calls == 3
    assert sonnet.calls == 1
    assert res["attempt"] == 4
    assert res["passed"] is True
    assert res["escalated"] is True
    assert res["model_used"] == "au.anthropic.claude-sonnet-4-6"
    spans = EvalDatabase(db_path)._query("SELECT stage, model_id, escalated FROM run_spans")
    assert any(sp["escalated"] == 1 and sp["model_id"] == "au.anthropic.claude-sonnet-4-6" for sp in spans)
