"""Tests for FastAPI v2 intelligence server and AWS result_handler."""

from __future__ import annotations

import io
import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from api.server import DEFAULT_DB_PATH, DEFAULT_NOTICES_DIR, create_app
from aws.handlers import ingest_handler, result_handler
from src.bedrock_client import ExtractionResult
from src.schema import ApplySection, BenefitSection, FactAmount, FactEntry, PolicyFactTable, WhoSection


class _FakeS3:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_kw: object) -> None:
        self.objects[(Bucket, Key)] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, object]:
        if (Bucket, Key) not in self.objects:
            raise KeyError(f"NoSuchKey: {Key}")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class _FakeSQS:
    def __init__(self) -> None:
        self.messages: list[dict[str, object]] = []

    def send_message(self, *, QueueUrl: str, MessageBody: str) -> None:
        self.messages.append({"QueueUrl": QueueUrl, "MessageBody": MessageBody})


class _MockBedrockExtractor:
    def extract_with_retry(self, notice_text: str) -> ExtractionResult:
        table = PolicyFactTable(
            policy="청년 월세 지원",
            issuer="경기도",
            who=WhoSection(
                headline="경기도 무주택 청년",
                all=[FactEntry(text="만 19세~34세 무주택 청년", quote="만 19세~34세 무주택 청년 (주민등록 포함)")],
            ),
            benefit=BenefitSection(
                headline="월세 지원",
                amount=FactAmount(label="월세", text="월 최대 20만 원", quote="월 최대 20만 원, 최대 12개월 지원"),
            ),
            apply=ApplySection(
                deadline=FactEntry(text="2026-12-31까지", quote="2026-12-31까지 온라인 복지로 접수"),
            ),
        )
        return ExtractionResult(
            fact_table=table,
            passed=True,
            attempts=1,
            model_id="bedrock-mock-haiku",
            input_tokens=100,
            output_tokens=50,
            violations=[],
        )


def _client(tmp_path: Path) -> TestClient:
    db_copy = tmp_path / "policy_kg_test.db"
    shutil.copy2(DEFAULT_DB_PATH, db_copy)
    app = create_app(
        db_path=db_copy,
        notices_dir=DEFAULT_NOTICES_DIR,
        extractor=_MockBedrockExtractor(),
    )
    return TestClient(app)


def test_health_and_kg_endpoints(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["policies"] >= 100
    assert h["rag_chunks"] > 0

    r_stats = client.get("/kg/stats")
    assert r_stats.status_code == 200
    stats = r_stats.json()
    assert stats["policies"] >= 100
    assert len(stats["regions"]) > 0
    assert len(stats["domains"]) > 0

    r_list = client.get("/kg/policies", params={"limit": 5})
    assert r_list.status_code == 200
    items = r_list.json()["items"]
    assert len(items) == 5
    pid = items[0]["policy_id"]

    r_rel = client.get(f"/kg/policies/{pid}/related")
    assert r_rel.status_code == 200
    assert r_rel.json()["policy"]["policy_id"] == pid

    r_txt = client.get(f"/kg/policies/{pid}/text")
    assert r_txt.status_code == 200
    assert len(r_txt.json()["text"]) > 50


def test_rag_search_and_curation_agent(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r_rag = client.post(
        "/rag/search",
        json={"query": "청년 월세 지원", "top_k": 3, "mode": "hybrid", "query_scope": "local"},
    )
    assert r_rag.status_code == 200
    rag_body = r_rag.json()
    assert len(rag_body["hits"]) > 0
    assert rag_body["latency_ms"] >= 0

    r_agent = client.post(
        "/agent/curate",
        json={"request": "청년 주거 월세 지원 정책 모아줘", "max_retries": 1},
    )
    assert r_agent.status_code == 200
    agent_body = r_agent.json()
    assert agent_body["passed"] is True
    assert len(agent_body["trace"]) >= 5
    assert agent_body["draft"]["shorts_script"]
    assert len(agent_body["draft"]["card_news_slides"]) >= 1


def test_hitl_feedback_closed_loop_and_analyze(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r_fb = client.post(
        "/hitl/feedback",
        json={
            "rule_type": "required_clause",
            "pattern": "자부담 비율",
            "guidance": "자부담 비율이 있으면 반드시 괄호와 함께 명시",
            "domain": "금융·자금",
        },
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["saved"] is True

    r_mem = client.get("/hitl/memories")
    assert r_mem.status_code == 200
    patterns = [m["pattern"] for m in r_mem.json()["items"]]
    assert "자부담 비율" in patterns

    notice = (
        "경기도 청년 월세 한시 특별지원 사업 공고\n"
        "지원 대상: 만 19세~34세 무주택 청년 (주민등록 포함)\n"
        "지원 금액: 월 최대 20만 원, 최대 12개월 지원\n"
        "신청 마감: 2026-12-31까지 온라인 복지로 접수\n"
    )
    r_analyze = client.post("/analyze", json={"notice_text": notice, "policy_hint": "청년 월세 지원"})
    assert r_analyze.status_code == 200
    analyzed = r_analyze.json()
    assert analyzed["passed"] is True
    assert analyzed["fact_table"]["policy"] == "청년 월세 지원"
    job_id = analyzed["job_id"]

    r_res = client.get(f"/results/{job_id}")
    assert r_res.status_code == 200
    assert r_res.json()["job_id"] == job_id


def test_topic_select_bundle_and_curations(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r_sel = client.post("/topic/select", json={"topic": "청년 월세 주거 지원", "limit": 20})
    assert r_sel.status_code == 200
    sel = r_sel.json()
    assert len(sel["selected_ids"]) >= 1
    assert len(sel["selected_policies"]) == len(sel["selected_ids"])

    r_bun = client.post("/policies/bundle-text", json={"policy_ids": sel["selected_ids"][:2]})
    assert r_bun.status_code == 200
    bun = r_bun.json()
    assert len(bun["text"]) > 100
    assert "target_audience" in bun and len(bun["target_audience"]) > 0

    r_implicit = client.post(
        "/hitl/analyze-edits",
        json={
            "policy_ids": sel["selected_ids"][:2],
            "original_script": "누구나 신청할 수 있는 월세 지원입니다.",
            "approved_script": "만 19세~34세 청년 (주민등록 포함)만 신청할 수 있으며 자부담 조건이 있습니다.",
            "original_screen": "누구나 신청",
            "approved_screen": "청년 (주민등록 포함)",
            "rejected_scripts": ["무조건 지급되는 지원금"],
        },
    )
    assert r_implicit.status_code == 200
    imp = r_implicit.json()
    assert imp["analyzed"] is True
    assert imp["saved_count"] >= 3

    r_cur = client.get("/curations")
    assert r_cur.status_code == 200
    cur_items = r_cur.json()["items"]
    assert len(cur_items) == 3
    assert cur_items[0]["draft"]["shorts_script"]

    r_step1 = client.post(
        "/hitl/analyze-edits",
        json={
            "stage": "step1_select",
            "policy_ids": ["DEV_01"],
            "selection_diff": "AI 추천 DEV_02 -> 사용자 선택 DEV_01",
            "original_script": "DEV_02",
            "approved_script": "DEV_01",
        },
    )
    assert r_step1.status_code == 200
    assert r_step1.json()["saved_count"] == 1

    r_gap1 = client.post(
        "/telemetry/feature-gap",
        json={"step": "step5_ai_edit", "capability_key": "color", "sample_request": "배경색 파란색으로 변경"},
    )
    assert r_gap1.status_code == 200
    assert r_gap1.json()["hit_count"] == 1

    r_gap2 = client.post(
        "/telemetry/feature-gap",
        json={"step": "step5_ai_edit", "capability_key": "color", "sample_request": "제목 글자색 노란색으로"},
    )
    assert r_gap2.status_code == 200
    assert r_gap2.json()["hit_count"] == 2

    r_ufb = client.post(
        "/telemetry/feedback",
        json={"screen": "2단계 대본", "kind": "기능 제안", "text": "자막 폰트 크기 조절 추가", "include_log": False},
    )
    assert r_ufb.status_code == 200
    assert r_ufb.json()["saved"] is True

    r_sum = client.get("/telemetry/summary")
    assert r_sum.status_code == 200
    assert len(r_sum.json()["feature_requests"]) >= 1
    assert len(r_sum.json()["user_feedbacks"]) >= 1


def test_aws_result_handler() -> None:
    s3 = _FakeS3()
    sqs = _FakeSQS()
    notice = "서울특별시 청년 지원 공고입니다. " * 6
    ing = ingest_handler({"body": json.dumps({"notice_text": notice})}, s3_client=s3, sqs_client=sqs)
    assert ing["statusCode"] == 202
    job_id = json.loads(ing["body"])["job_id"]

    pending = result_handler({"pathParameters": {"job_id": job_id}}, s3_client=s3)
    assert pending["statusCode"] == 202
    assert json.loads(pending["body"])["status"] == "pending"

    s3.put_object(
        Bucket="policy-studio-notices",
        Key=f"results/{job_id}.json",
        Body=json.dumps({"job_id": job_id, "passed": True}).encode("utf-8"),
    )
    done = result_handler({"pathParameters": {"job_id": job_id}}, s3_client=s3)
    assert done["statusCode"] == 200
    assert json.loads(done["body"])["status"] == "completed"

    bad = result_handler({"pathParameters": {"job_id": "invalid-id"}}, s3_client=s3)
    assert bad["statusCode"] == 400


def test_topic_select_unlimited_and_sub_region(tmp_path: Path) -> None:
    client = _client(tmp_path)

    r_all = client.post("/topic/select", json={"topic": "", "limit": 0})
    assert r_all.status_code == 200
    body = r_all.json()
    items = body["other_policies"]
    assert len(items) >= 111

    by_id = {item["policy_id"]: item for item in items}
    assert by_id["DEV_01"]["primary_region"] == "경기"
    assert by_id["DEV_01"]["sub_region"] == "고양시"
    assert by_id["PBLN_000000000128208"]["primary_region"] == "경기"
    assert by_id["PBLN_000000000128208"]["sub_region"] == "평택시"
    assert by_id["PBLN_000000000128291"]["primary_region"] == "서울"
    assert by_id["PBLN_000000000128291"]["sub_region"] == "노원구"
    assert by_id["PBLN_000000000128282"]["sub_region"] is None
    assert by_id["PBLN_000000000128293"]["sub_region"] is None
