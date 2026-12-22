"""Offline unit tests for Policy Ontology, Knowledge Graph, SQL v3 queries, and Cypher export."""

from __future__ import annotations

from pathlib import Path

from src.kg_store import PolicyKnowledgeGraph
from src.ontology import extract_policy_profile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def test_extract_bizinfo_notice_real_title_and_constraints() -> None:
    notice_path = NOTICES_DIR / "PBLN_000000000128258.txt"
    text = notice_path.read_text(encoding="utf-8")
    meta = {
        "id": "PBLN_000000000128258",
        "title": "행사정보",
        "category": "품목별 법정의무 인증제도",
        "source": "bizinfo.go.kr",
        "split": "holdout",
        "content_hash": "abc123",
    }
    profile = extract_policy_profile(meta, text)

    assert profile.title != "행사정보"
    assert "청년어촌정착" in profile.title
    assert profile.issuer == "경상북도"
    assert "경북" in profile.regions
    assert "청년" in profile.targets
    assert profile.deadline_month == "2026-12"
    assert profile.max_amount_krw == 1_100_000
    constraint_labels = {c[0] for c in profile.constraints}
    assert "거주지제한" in constraint_labels
    assert "연령제한" in constraint_labels
    for _, quote in profile.constraints:
        assert len(quote) > 0


def test_extract_existing_notice_profile() -> None:
    text = (NOTICES_DIR / "DEV_01.txt").read_text(encoding="utf-8")
    meta = {
        "id": "DEV_01",
        "title": "8_고양시_장애인스포츠강좌이용권(11.27마감).hwp",
        "category": "복지·체육",
        "source": "existing_11",
        "split": "dev",
        "content_hash": "def456",
    }
    profile = extract_policy_profile(meta, text)

    assert "고양시" in profile.title
    assert "경기" in profile.regions
    assert "장애인" in profile.targets
    assert "복지·체육" in profile.domains
    assert "바우처·이용권" in profile.benefits
    assert profile.deadline_month == "2026-11"


def test_build_kg_from_111_corpus_and_sql_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "test_kg.db"
    kg = PolicyKnowledgeGraph(db_path)
    counts = kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)

    assert counts["policies"] == 111
    assert counts["nodes"] > 111
    assert counts["edges"] > 500

    stats = kg.get_stats()
    assert set(stats["nodes_by_type"].keys()) == {
        "Policy",
        "Organization",
        "Region",
        "TargetGroup",
        "Domain",
        "BenefitType",
        "Constraint",
    }
    assert stats["edges_by_type"].get("SIMILAR_POLICY", 0) > 0
    assert stats["edges_by_type"].get("OVERLAP_RISK", 0) > 0

    analytics = kg.query_analytics_v3()
    assert len(analytics["Q7"]) > 0
    assert len(analytics["Q8"]) > 0
    assert len(analytics["Q9"]) > 0


def test_find_related_policies_and_overlap_risk(tmp_path: Path) -> None:
    kg = PolicyKnowledgeGraph(tmp_path / "test_kg.db")
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)

    related = kg.find_related_policies("DEV_01", top_k=5)
    assert len(related) > 0
    related_ids = {r["policy_id"] for r in related}
    assert "DEV_05" in related_ids
    for item in related:
        assert item["score"] >= 0.45
        assert isinstance(item["shared_domains"], list)


def test_search_by_ontology_multi_filter(tmp_path: Path) -> None:
    kg = PolicyKnowledgeGraph(tmp_path / "test_kg.db")
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)

    matches = kg.search_by_ontology(target="청년", deadline_month="2026-12", limit=10)
    assert len(matches) > 0
    for row in matches:
        assert "청년" in row["targets"]
        assert row["deadline_month"] == "2026-12"


def test_export_cypher_valid_syntax(tmp_path: Path) -> None:
    kg = PolicyKnowledgeGraph(tmp_path / "test_kg.db")
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)

    cypher = kg.export_cypher(limit_policies=5)
    assert "MERGE (" in cypher
    assert ":Policy {" in cypher
    assert "]->(" in cypher
