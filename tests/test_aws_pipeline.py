"""End-to-end tests for Bedrock extractor, AWS Lambda handlers, and SAM template."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from aws.handlers import ingest_handler, worker_handler
from src.bedrock_client import BedrockFactExtractor
from src.db import EvalDatabase
from src.schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    FactEntry,
    PolicyFactTable,
    WhoSection,
)

BASE_DIR = Path(__file__).resolve().parents[1]
NOTICES_DIR = BASE_DIR / "data" / "notices"
TEMPLATE_PATH = BASE_DIR / "aws" / "template.yaml"


class FakeBedrockClient:
    """Return scripted responses and record prompts and modelIds passed to Bedrock Converse."""

    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)
        self.prompts: list[str] = []
        self.model_ids: list[str] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        prompt = kwargs["messages"][0]["content"][0]["text"]
        self.prompts.append(prompt)
        self.model_ids.append(str(kwargs.get("modelId", "")))
        text = self._payloads.pop(0)
        return {
            "output": {"message": {"content": [{"text": text}]}},
            "usage": {"inputTokens": 500, "outputTokens": 200},
        }


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **_: Any) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = Body
        return {"ETag": "fake-etag"}

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}


class FakeSQSClient:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    def send_message(self, QueueUrl: str, MessageBody: str) -> dict[str, Any]:
        self.messages.append({"QueueUrl": QueueUrl, "body": MessageBody})
        return {"MessageId": f"msg-{len(self.messages)}"}


def _kpass_table_json(hallucinate: bool) -> str:
    amount_text = "일반 20%, 청년 30%, 추가 999,000원" if hallucinate else "일반 20%, 청년 30%, 저소득층 53.3%"
    table = PolicyFactTable(
        policy="2026년 K-패스 대중교통비 환급 지원사업",
        issuer="국토교통부",
        who=WhoSection(
            headline="월 15회 이상 대중교통 이용 국민",
            all=[
                FactEntry(
                    text="월 15회 이상 대중교통 이용",
                    quote="월 15회 이상 대중교통(시내·마을버스, 지하철, 광역버스, GTX 등)을 이용하는 국민",
                    scope="key",
                )
            ],
        ),
        benefit=BenefitSection(
            headline="대중교통비 환급",
            amount=FactAmount(
                label="환급 비율",
                text=amount_text,
                quote="일반 20%, 청년 30%, 저소득층 53.3% 환급",
            ),
        ),
        apply=ApplySection(),
    )
    return table.model_dump_json()


def test_bedrock_extractor_retries_on_hallucination_and_recovers() -> None:
    notice = (NOTICES_DIR / "10_kpass-notice.txt").read_text(encoding="utf-8")
    fake_client = FakeBedrockClient(
        [
            _kpass_table_json(hallucinate=True),
            f"```json\n{_kpass_table_json(hallucinate=False)}\n```",
        ]
    )
    extractor = BedrockFactExtractor(client=fake_client, max_retries=2)
    result = extractor.extract_with_retry(notice)

    assert result.passed is True
    assert result.attempts == 2
    assert result.input_tokens == 1000
    assert result.output_tokens == 400
    assert "unstated_number" in fake_client.prompts[1]
    assert "999000" in fake_client.prompts[1]


def test_ingest_and_worker_end_to_end_with_fake_aws() -> None:
    notice = (NOTICES_DIR / "10_kpass-notice.txt").read_text(encoding="utf-8")
    s3 = FakeS3Client()
    sqs = FakeSQSClient()

    ingest_res = ingest_handler(
        {"body": json.dumps({"notice_text": notice, "policy_hint": "K-패스"})},
        s3_client=s3,
        sqs_client=sqs,
    )
    assert ingest_res["statusCode"] == 202
    ingest_body = json.loads(ingest_res["body"])
    job_id = ingest_body["job_id"]
    assert len(sqs.messages) == 1

    fake_bedrock = FakeBedrockClient(
        [_kpass_table_json(hallucinate=True), _kpass_table_json(hallucinate=False)]
    )
    extractor = BedrockFactExtractor(client=fake_bedrock)
    worker_res = worker_handler(
        {"Records": sqs.messages},
        s3_client=s3,
        extractor=extractor,
    )

    assert worker_res["processed"] == 1
    assert worker_res["passed_count"] == 1
    assert worker_res["blocked_count"] == 0

    stored_keys = [key for _, key in s3.objects]
    result_key = f"results/{job_id}.json"
    assert result_key in stored_keys

    bucket = ingest_body["s3_uri"].split("/")[2]
    saved_json = json.loads(s3.objects[(bucket, result_key)].decode("utf-8"))
    assert saved_json["passed"] is True
    assert saved_json["attempts"] == 2
    assert len(saved_json["evidence_matches"]) == 2
    assert all(m["score"] >= 0.6 for m in saved_json["evidence_matches"])


def test_ingest_rejects_too_short_notice() -> None:
    res = ingest_handler(
        {"body": json.dumps({"notice_text": "너무 짧은 공고문"})},
        s3_client=FakeS3Client(),
        sqs_client=FakeSQSClient(),
    )
    assert res["statusCode"] == 400


def test_sam_template_declares_enterprise_security_resources() -> None:
    yaml_text = TEMPLATE_PATH.read_text(encoding="utf-8")
    for required_token in (
        "PublicAccessBlockConfiguration",
        "BucketEncryption",
        "AWS::SQS::Queue",
        "RedrivePolicy",
        "AWS::SecretsManager::Secret",
        "bedrock:InvokeModel",
        "AWS::CloudWatch::Alarm",
        "POST",
        "BedrockEscalationModelId",
        "inference-profile/${BedrockModelId}",
        "inference-profile/${BedrockEscalationModelId}",
    ):
        assert required_token in yaml_text
    assert "inference-profile/*" not in yaml_text
    assert "foundation-model/anthropic.claude-*" not in yaml_text


def test_worker_reuses_sha256_cached_result_without_calling_bedrock() -> None:
    notice = (NOTICES_DIR / "10_kpass-notice.txt").read_text(encoding="utf-8")
    s3 = FakeS3Client()
    sqs = FakeSQSClient()

    first_ingest = ingest_handler(
        {"body": json.dumps({"notice_text": notice})},
        s3_client=s3,
        sqs_client=sqs,
    )
    second_ingest = ingest_handler(
        {"body": json.dumps({"notice_text": notice})},
        s3_client=s3,
        sqs_client=sqs,
    )
    assert first_ingest["statusCode"] == 202
    assert second_ingest["statusCode"] == 202
    assert len(sqs.messages) == 2

    fake_bedrock = FakeBedrockClient([_kpass_table_json(hallucinate=False)])
    extractor = BedrockFactExtractor(client=fake_bedrock)

    res1 = worker_handler({"Records": [sqs.messages[0]]}, s3_client=s3, extractor=extractor)
    res2 = worker_handler({"Records": [sqs.messages[1]]}, s3_client=s3, extractor=extractor)

    assert res1["results"][0]["cache_hit"] is False
    assert res2["results"][0]["cache_hit"] is True
    assert res2["passed_count"] == 1
    assert len(fake_bedrock.prompts) == 1


def test_bedrock_extractor_escalates_to_sonnet_after_two_retries_and_logs_span(
    tmp_path: Path,
) -> None:
    notice = (NOTICES_DIR / "10_kpass-notice.txt").read_text(encoding="utf-8")
    fake_client = FakeBedrockClient(
        [
            _kpass_table_json(hallucinate=True),
            _kpass_table_json(hallucinate=True),
            _kpass_table_json(hallucinate=True),
            _kpass_table_json(hallucinate=False),
        ]
    )
    db = EvalDatabase(tmp_path / "escalation.db")
    extractor = BedrockFactExtractor(
        model_id="au.anthropic.claude-haiku-4-5-20251001-v1:0",
        escalation_model_id="au.anthropic.claude-sonnet-4-6",
        max_retries=2,
        client=fake_client,
    )
    result = extractor.extract_with_retry(
        notice, db=db, run_id="esc_run_1", case_id="kpass_case"
    )

    assert result.passed is True
    assert result.escalated is True
    assert result.attempts == 4
    assert result.model_id == "au.anthropic.claude-sonnet-4-6"
    assert fake_client.model_ids == [
        "au.anthropic.claude-haiku-4-5-20251001-v1:0",
        "au.anthropic.claude-haiku-4-5-20251001-v1:0",
        "au.anthropic.claude-haiku-4-5-20251001-v1:0",
        "au.anthropic.claude-sonnet-4-6",
    ]
    rows = db._query("SELECT stage, model_id, escalated, status FROM run_spans ORDER BY span_id")
    assert len(rows) == 4
    assert rows[-1]["stage"] == "bedrock_escalation"
    assert rows[-1]["model_id"] == "au.anthropic.claude-sonnet-4-6"
    assert rows[-1]["escalated"] == 1
    assert rows[-1]["status"] == "passed"
