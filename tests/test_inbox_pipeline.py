"""Tests for multi-source connectors (Gyeonggi/Goyang/Bizinfo) and HITL inbox pipeline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import DEFAULT_DB_PATH, DEFAULT_NOTICES_DIR, create_app
from src.connectors import (
    BizinfoConnector,
    CollectedNotice,
    GoyangConnector,
    GyeonggiConnector,
)
from src.inbox_pipeline import AutonomousPolicyPipeline


def test_connectors_html_parsers() -> None:
    gg_list_html = '<a href="/briefing/brief_gongbo_view.do?BS_CODE=s017&number=72359">경기도 청년 지원</a>'
    assert GyeonggiConnector.parse_list_html(gg_list_html) == ["72359"]
    gg_detail_html = (
        '<h3 class="view_tit">경기도 청년 월세 지원 공고</h3>'
        '<div class="view_cont">경기도에 거주하는 만 19~34세 무주택 청년에게 월 최대 20만 원을 12개월 동안 지원합니다. '
        '신청 기간은 2026년 12월 31일까지이며 온라인 복지로 누리집에서 접수합니다. 중복 지원은 불가하며 소득 기준을 확인하세요.</div>'
    )
    gg_item = GyeonggiConnector.parse_detail_html("72359", gg_detail_html)
    assert gg_item is not None
    assert gg_item.policy_id == "GG_72359"
    assert gg_item.source_label == "경기도"

    gy_list_html = """<a href="#" onclick="fnView('1030','20261222141301475','/www','-1','1','');">고양시 공고</a>"""
    assert GoyangConnector.parse_list_html(gy_list_html) == ["20261222141301475"]
    gy_detail_html = (
        '<h4 class="article-subject">고양시 청년 창업 지원사업</h4>'
        '<div class="article-detail"><p>고양특례시 관내 예비창업자에게 사업화 자금 최대 1,000만 원을 지원합니다. '
        '신청 마감은 2026년 11월 30일까지입니다. 중복 지원은 불가하며 고양시 누리집에서 온라인으로 신청하세요.</p></div></div>'
    )
    gy_item = GoyangConnector.parse_detail_html("20261222141301475", gy_detail_html)
    assert gy_item is not None
    assert gy_item.policy_id == "GOYANG_20261222141301475"
    assert gy_item.source_label == "고양시"

    bz_list_html = '<a href="view.do?pblancId=PBLN_000000000999999">기업마당 공고</a>'
    assert BizinfoConnector.parse_list_html(bz_list_html) == ["PBLN_000000000999999"]


def test_autonomous_pipeline_sync_feedback_and_decision(tmp_path: Path) -> None:
    db_copy = tmp_path / "policy_kg.db"
    shutil.copy2(DEFAULT_DB_PATH, db_copy)
    corpus_copy = tmp_path / "corpus"
    shutil.copytree(DEFAULT_NOTICES_DIR.parent, corpus_copy)
    notices_copy = corpus_copy / "notices"

    class _FakeConnector:
        def __init__(self, sid: str, label: str, pid: str) -> None:
            self.source_id = sid
            self.source_label = label
            self._pid = pid

        def fetch_recent(self, limit: int = 3) -> list[CollectedNotice]:
            text = (
                f"{self.source_label} 청년 월세 지원 공고\n"
                "지원 대상: 만 19세~34세 무주택 청년 (주민등록 포함)\n"
                "지원 금액: 월 최대 20만 원 지원\n"
                "신청 마감: 2026-12-31까지 온라인 접수 (타 사업과 중복 지원 불가)\n"
            )
            return [
                CollectedNotice(
                    policy_id=self._pid,
                    title=f"{self.source_label} 청년 월세 지원",
                    category="주거",
                    source=self.source_id,
                    source_label=self.source_label,
                    text=text,
                    url="https://example.go.kr/notice",
                    content_hash=f"hash_{self._pid}",
                )
            ][:limit]

    pipeline = AutonomousPolicyPipeline(
        db_copy,
        notices_copy,
        connectors=[_FakeConnector("gg_gnews", "경기도", "GG_TEST_1")],
    )
    sync_res = pipeline.sync_and_process(limit_per_source=1, force=True)
    assert sync_res["skipped"] is False
    assert sync_res["collected"] == 1
    assert sync_res["source_counts"]["경기도"] == 1

    # Second call within TTL skips network fetch
    ttl_res = pipeline.sync_and_process(limit_per_source=1, force=False, ttl_hours=6)
    assert ttl_res["skipped"] is True

    inbox = pipeline.list_inbox()
    assert inbox["stats"]["total"] >= 10
    assert any(it["policy_id"] == "GG_TEST_1" for it in inbox["items"])

    fb = pipeline.submit_feedback(
        policy_id="GG_TEST_1",
        rule_type="required_clause",
        pattern="중복 지원 불가",
        guidance="중복 지원 불가 조건을 카드뉴스에 반드시 표기",
    )
    assert fb["rule"]["pattern"] == "중복 지원 불가"
    assert fb["item"]["policy_id"] == "GG_TEST_1"

    dec = pipeline.decide("GG_TEST_1", "approved")
    assert dec["item"]["status"] == "approved"
    assert "청년 월세 지원" in dec["notice_text"]


def test_inbox_api_endpoints(tmp_path: Path) -> None:
    db_copy = tmp_path / "policy_kg.db"
    shutil.copy2(DEFAULT_DB_PATH, db_copy)
    app = create_app(db_path=db_copy, notices_dir=DEFAULT_NOTICES_DIR)
    client = TestClient(app)

    r_inbox = client.get("/inbox")
    assert r_inbox.status_code == 200
    body = r_inbox.json()
    assert body["stats"]["total"] >= 1
    first_pid = body["items"][0]["policy_id"]

    r_fb = client.post(
        f"/inbox/{first_pid}/feedback",
        json={
            "rule_type": "parenthetical_caveat",
            "pattern": "주민등록 포함",
            "guidance": "괄호 단서를 생략하지 말 것",
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["item"]["policy_id"] == first_pid

    r_dec = client.post(f"/inbox/{first_pid}/decision", json={"decision": "approved"})
    assert r_dec.status_code == 200
    assert r_dec.json()["item"]["status"] == "approved"
    assert len(r_dec.json()["notice_text"]) > 20

    r_proxy = client.post(
        "/proxy/llm",
        json={"system": "sys", "user": "usr"},
    )
    assert r_proxy.status_code == 503
