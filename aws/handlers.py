"""AWS Lambda handlers for async policy ingestion and Bedrock+guardrail processing."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Optional

from src.bedrock_client import BedrockFactExtractor
from src.retriever import chunk_notice, retrieve_evidence

_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


def _aws_client(service: str) -> Any:
    import boto3  # type: ignore[import-not-found]

    return boto3.client(service)


def _json_response(status_code: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": {"Content-Type": "application/json; charset=utf-8"},
        "body": json.dumps(payload, ensure_ascii=False),
    }


def ingest_handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    s3_client: Any = None,
    sqs_client: Any = None,
) -> dict[str, Any]:
    """Validate POST /analyze payload, store raw notice in S3, and enqueue SQS job."""
    raw_body = event.get("body") or "{}"
    try:
        body = json.loads(raw_body) if isinstance(raw_body, str) else dict(raw_body)
    except json.JSONDecodeError:
        return _json_response(400, {"error": "Invalid JSON body"})

    notice_text = str(body.get("notice_text") or "").strip()
    if len(notice_text) < 80:
        return _json_response(
            400, {"error": "notice_text must be at least 80 characters"}
        )

    content_hash = hashlib.sha256(notice_text.encode("utf-8")).hexdigest()
    job_id = content_hash[:12]
    bucket = os.getenv("NOTICE_BUCKET", "policy-studio-notices")
    queue_url = os.getenv("ANALYSIS_QUEUE_URL", "https://sqs.example/analysis")
    s3_key = f"raw/{content_hash}.txt"

    s3 = s3_client or _aws_client("s3")
    sqs = sqs_client or _aws_client("sqs")

    s3.put_object(
        Bucket=bucket,
        Key=s3_key,
        Body=notice_text.encode("utf-8"),
        ContentType="text/plain; charset=utf-8",
    )
    sqs.send_message(
        QueueUrl=queue_url,
        MessageBody=json.dumps(
            {
                "job_id": job_id,
                "s3_bucket": bucket,
                "s3_key": s3_key,
                "content_hash": content_hash,
                "policy_hint": body.get("policy_hint"),
            },
            ensure_ascii=False,
        ),
    )

    return _json_response(
        202,
        {
            "job_id": job_id,
            "content_hash": content_hash,
            "s3_uri": f"s3://{bucket}/{s3_key}",
            "status": "queued",
        },
    )


def worker_handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    s3_client: Any = None,
    extractor: Optional[BedrockFactExtractor] = None,
) -> dict[str, Any]:
    """Consume SQS messages, run Bedrock+guardrails+RAG, and write results to S3."""
    s3 = s3_client or _aws_client("s3")
    fact_extractor = extractor or BedrockFactExtractor(
        model_id=os.getenv(
            "BEDROCK_MODEL_ID", "au.anthropic.claude-haiku-4-5-20251001-v1:0"
        )
    )

    results: list[dict[str, Any]] = []
    passed_count = 0
    blocked_count = 0

    for record in event.get("Records", []):
        msg = json.loads(record["body"])
        job_id = msg["job_id"]
        bucket = msg["s3_bucket"]
        s3_key = msg["s3_key"]
        content_hash = msg["content_hash"]

        obj = s3.get_object(Bucket=bucket, Key=s3_key)
        notice_text = obj["Body"].read().decode("utf-8")

        result_key = f"results/{job_id}.json"
        cached_payload: Optional[dict[str, Any]] = None
        try:
            cached_obj = s3.get_object(Bucket=bucket, Key=result_key)
            candidate = json.loads(cached_obj["Body"].read().decode("utf-8"))
            if candidate.get("content_hash") == content_hash:
                cached_payload = candidate
        except Exception:
            cached_payload = None

        if cached_payload is not None:
            cached_passed = bool(cached_payload.get("passed"))
            if cached_passed:
                passed_count += 1
            else:
                blocked_count += 1
            results.append(
                {
                    "job_id": job_id,
                    "passed": cached_passed,
                    "result_s3_uri": f"s3://{bucket}/{result_key}",
                    "cache_hit": True,
                }
            )
            continue

        extraction = fact_extractor.extract_with_retry(notice_text)
        evidence_matches: list[dict[str, Any]] = []
        if extraction.fact_table is not None:
            chunks = chunk_notice(notice_text)
            for path, entry in extraction.fact_table.iter_entries():
                top = retrieve_evidence(entry.quote, chunks, top_k=1)
                evidence_matches.append(
                    {
                        "section_path": path,
                        "chunk_id": top[0].chunk_id if top else None,
                        "score": top[0].score if top else 0.0,
                    }
                )

        if extraction.passed:
            passed_count += 1
        else:
            blocked_count += 1

        output_payload = {
            "job_id": job_id,
            "content_hash": content_hash,
            "passed": extraction.passed,
            "attempts": extraction.attempts,
            "model_id": extraction.model_id,
            "tokens": {
                "input": extraction.input_tokens,
                "output": extraction.output_tokens,
            },
            "fact_table": (
                extraction.fact_table.model_dump()
                if extraction.fact_table is not None
                else None
            ),
            "evidence_matches": evidence_matches,
            "violations": [v.model_dump() for v in extraction.violations],
        }
        s3.put_object(
            Bucket=bucket,
            Key=result_key,
            Body=json.dumps(output_payload, ensure_ascii=False, indent=2).encode(
                "utf-8"
            ),
            ContentType="application/json; charset=utf-8",
        )
        results.append(
            {
                "job_id": job_id,
                "passed": extraction.passed,
                "result_s3_uri": f"s3://{bucket}/{result_key}",
                "cache_hit": False,
            }
        )

    return {
        "processed": len(results),
        "passed_count": passed_count,
        "blocked_count": blocked_count,
        "results": results,
    }


def result_handler(
    event: dict[str, Any],
    context: Any = None,
    *,
    s3_client: Any = None,
) -> dict[str, Any]:
    """Serve GET /results/{job_id} from S3, returning 202 while processing."""
    path_params = event.get("pathParameters") or {}
    job_id = str(path_params.get("job_id") or "").strip().lower()
    if not _JOB_ID_RE.match(job_id):
        return _json_response(400, {"error": "Invalid job_id format"})

    bucket = os.getenv("NOTICE_BUCKET", "policy-studio-notices")
    result_key = f"results/{job_id}.json"
    s3 = s3_client or _aws_client("s3")

    try:
        obj = s3.get_object(Bucket=bucket, Key=result_key)
        payload = json.loads(obj["Body"].read().decode("utf-8"))
        return _json_response(200, {**payload, "status": "completed"})
    except Exception as exc:
        code = (
            getattr(exc, "response", {})
            .get("Error", {})
            .get("Code", "")
        )
        if code in ("NoSuchKey", "404") or "NoSuchKey" in str(exc):
            return _json_response(202, {"job_id": job_id, "status": "pending"})
        return _json_response(500, {"error": str(exc)})
