"""Offline unit tests for v3 Long-Term Memory HITL Feedback Closed-Loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from src.curation_agent import (
    CurationPackage,
    GroundedDeterministicSynthesizer,
    PolicyCurationAgent,
)
from src.kg_store import PolicyKnowledgeGraph
from src.memory_store import PolicyMemoryStore
from src.vector_rag import HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def _setup_env(tmp_path: Path) -> tuple[Path, PolicyKnowledgeGraph, HybridPolicyRAG, PolicyMemoryStore]:
    db_path = tmp_path / "memory_test.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    mem = PolicyMemoryStore(db_path)
    return db_path, kg, rag, mem


def test_memory_store_save_deduplicate_and_recall(tmp_path: Path) -> None:
    store = PolicyMemoryStore(tmp_path / "mem.db")
    r1 = store.save_feedback(
        domain="금융·자금",
        target="청년",
        rule_type="parenthetical_caveat",
        pattern="주민등록 포함",
        guidance="괄호 단서 유지",
        source_policy_id="PBLN_000000000128258",
    )
    assert r1.hit_count == 1

    r2 = store.save_feedback(
        domain="금융·자금",
        target="청년",
        rule_type="parenthetical_caveat",
        pattern="주민등록 포함",
        guidance="괄호 단서 반드시 유지",
        source_policy_id="PBLN_000000000128258",
    )
    assert r2.memory_id == r1.memory_id
    assert r2.hit_count == 2

    recalled = store.recall_rules(domains=["금융·자금"], targets=["청년"])
    assert len(recalled) == 1
    assert recalled[0].pattern == "주민등록 포함"

    no_match = store.recall_rules(domains=["교통"], targets=["장애인"])
    assert no_match == []


def test_agent_recalls_hitl_memory_and_preserves_parenthetical_caveat(tmp_path: Path) -> None:
    db_path, kg, rag, mem = _setup_env(tmp_path)
    mem.save_feedback(
        domain="금융·자금",
        target="청년",
        rule_type="parenthetical_caveat",
        pattern="주민등록 포함",
        guidance="거주 요건 요약 시 괄호 안 법적 단서(주민등록 포함) 유지",
        source_policy_id="PBLN_000000000128258",
    )

    agent = PolicyCurationAgent(db_path, NOTICES_DIR, kg=kg, rag=rag, memory_store=mem)
    res = agent.run("PBLN_000000000128258 공고 숏폼과 카드뉴스 제작 전 주의사항 정리해 줘")

    assert res["passed"] is True
    assert len(res["memory_rules"]) >= 1
    p_slide = next(
        s for s in res["draft"]["card_news_slides"] if s["source_policy_id"] == "PBLN_000000000128258"
    )
    combined = f"{p_slide['title']} {' '.join(p_slide['bullets'])} {p_slide['evidence_quote']}"
    assert "주민등록 포함" in combined


def test_agent_guardrail_blocks_omitted_hitl_caveat_and_recovers_on_retry(tmp_path: Path) -> None:
    db_path, kg, rag, mem = _setup_env(tmp_path)
    mem.save_feedback(
        domain="금융·자금",
        target="청년",
        rule_type="parenthetical_caveat",
        pattern="주민등록 포함",
        guidance="괄호 단서 유지",
        source_policy_id="PBLN_000000000128258",
    )

    class _ForgetfulFirstAttemptSynthesizer:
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
            memory_rules: list[dict[str, Any]] | None = None,
        ) -> CurationPackage:
            self.calls += 1
            if self.calls == 1:
                # Simulate omitting the remembered caveat on attempt 1
                stripped = [dict(c, matched_memory_patterns=[]) for c in candidates]
                return self._inner.synthesize(
                    request=request,
                    mode=mode,
                    candidates=stripped,
                    overlap_warnings=overlap_warnings,
                    rag_evidence=rag_evidence,
                    previous_violations=previous_violations,
                    memory_rules=memory_rules,
                )
            return self._inner.synthesize(
                request=request,
                mode=mode,
                candidates=candidates,
                overlap_warnings=overlap_warnings,
                rag_evidence=rag_evidence,
                previous_violations=previous_violations,
                memory_rules=memory_rules,
            )

    synth = _ForgetfulFirstAttemptSynthesizer()
    agent = PolicyCurationAgent(
        db_path, NOTICES_DIR, kg=kg, rag=rag, synthesizer=synth, memory_store=mem
    )
    res = agent.run("PBLN_000000000128258 공고 숏폼과 카드뉴스 제작해 줘", max_retries=2)

    assert synth.calls == 2
    assert res["attempt"] == 2
    assert res["passed"] is True
    assert res["violations"] == []


def test_agent_guardrail_ignores_irrelevant_memory_rule_not_in_notice(tmp_path: Path) -> None:
    db_path, kg, rag, mem = _setup_env(tmp_path)
    mem.save_feedback(
        domain="복지·체육",
        rule_type="required_clause",
        pattern="존재하지않는특수조항",
        guidance="원문에 없을 때는 강제하지 않음",
    )
    agent = PolicyCurationAgent(db_path, NOTICES_DIR, kg=kg, rag=rag, memory_store=mem)
    res = agent.run("DEV_01 공고 숏폼과 카드뉴스 제작 전 유사 사업과 중복지원 주의사항 정리해 줘")
    assert res["passed"] is True


def test_seed_default_hitl_memories_idempotent(tmp_path: Path) -> None:
    store = PolicyMemoryStore(tmp_path / "seed.db")
    s1 = store.seed_default_hitl_memories()
    s2 = store.seed_default_hitl_memories()
    assert len(s1) == 2
    assert len(s2) == 2
    assert [r.memory_id for r in s1] == [r.memory_id for r in s2]
    assert all(r.hit_count == 1 for r in s2)
