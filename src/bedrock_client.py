"""Amazon Bedrock Converse API client with Tool Use structured output and guardrail retry loop."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError

from .db import EvalDatabase, SpanRecord
from .guardrails import Violation, validate_fact_table
from .schema import PolicyFactTable

DEFAULT_ESCALATION_MODEL_ID = "au.anthropic.claude-sonnet-4-6"
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class ExtractionResult(BaseModel):
    fact_table: Optional[PolicyFactTable] = None
    passed: bool
    attempts: int
    violations: list[Violation] = Field(default_factory=list)
    initial_violations: list[Violation] = Field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    model_id: str
    escalated: bool = False
    spans: list[dict[str, Any]] = Field(default_factory=list)


def _extract_json_object(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_RE.sub("", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def _inline_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Resolve $defs/$ref inline so Bedrock toolConfig accepts the schema cleanly."""
    defs = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                ref_name = node["$ref"].split("/")[-1]
                target = dict(defs.get(ref_name, {}))
                for k, v in node.items():
                    if k != "$ref":
                        target[k] = v
                return resolve(target)
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


class BedrockFactExtractor:
    """Extract PolicyFactTable via Amazon Bedrock Tool Use and auto-retry on guardrail blocks."""

    def __init__(
        self,
        model_id: str = "apac.amazon.nova-pro-v1:0",
        region_name: str = "ap-southeast-2",
        max_retries: int = 2,
        client: Any = None,
        escalation_model_id: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.region_name = region_name
        self.max_retries = max_retries
        self._client = client
        self.escalation_model_id: str = (
            os.getenv("BEDROCK_ESCALATION_MODEL_ID", DEFAULT_ESCALATION_MODEL_ID)
            if escalation_model_id is None
            else escalation_model_id
        )
        self._tool_schema = _inline_json_schema(PolicyFactTable.model_json_schema())

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "boto3가 설치되어 있지 않습니다. 실제 AWS Bedrock을 호출하려면 "
                "'pip install boto3' 후 AWS 자격 증명을 설정하세요."
            ) from exc
        self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def build_prompt(
        self,
        notice_text: str,
        previous_violations: Optional[list[Violation]] = None,
    ) -> str:
        parts = [
            "당신은 금융·정책 공고문 구조화 추출 엔진입니다.",
            "아래 공고문 원문만을 근거로 submit_fact_table 도구를 호출해 핵심 사실을 구조화하세요.",
            "필수 체크리스트 (누락 금지):",
            "1) 지원 대상(연령, 소득/중위소득 %, 거주/기업 요건)",
            "2) 지원 금액·비율·한도 및 모집 규모(명, 세대, 개사 등 숫자 포함)",
            "3) 신청 기간/마감일, 신청 방법, 제외 및 중복 지원 제한 조건",
            "규칙:",
            "- 모든 항목의 quote는 공고문 원문에 실제 등장하는 구절을 그대로 복사하세요.",
            "- quote는 원문의 연속된 한 구절을 글자 그대로 복사하세요. 서로 다른 두 줄을 쉼표(,)나 슬래시(/)로 합치지 말고, 불가피하게 두 줄을 인용할 때만 줄바꿈(\\n)으로 구분하세요.",
            "- 공고문에 해당 내용(예: 제외 대상, 마감일, 지급 방식)이 없으면 억지로 항목을 만들지 말고 빈 목록([]) 또는 null로 두세요. 절대 '없습니다'·'미정' 같은 설명을 quote에 쓰지 마세요.",
            "- 공고문에 없는 숫자·금액·지급 형태(현금/바우처 등)를 절대 지어내지 마세요.",
            "- 각 항목 text와 note는 200자 이내의 간결한 명사구로 작성하세요.",
            f"\n[공고문 원문]\n{notice_text}",
        ]
        if previous_violations:
            feedback = "\n".join(
                f"- [{v.rule}] ({v.path}): {v.detail}" for v in previous_violations
            )
            parts.append(
                "\n[직전 추출 검증 실패 사유 — 아래 오류만 고쳐서 submit_fact_table 도구를 다시 호출하세요]\n"
                + feedback
            )
        return "\n".join(parts)

    def _invoke_converse(
        self,
        prompt: str,
        max_tokens: int = 4096,
        model_id: Optional[str] = None,
    ) -> tuple[str, int, int]:
        client = self._get_client()
        response = client.converse(
            modelId=model_id or self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": max_tokens},
        )
        blocks = response["output"]["message"]["content"]
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        usage = response.get("usage", {})
        return (
            text,
            int(usage.get("inputTokens", 0)),
            int(usage.get("outputTokens", 0)),
        )

    def _invoke_structured(
        self,
        prompt: str,
        *,
        model_id: Optional[str] = None,
    ) -> tuple[str, int, int]:
        """Invoke Bedrock with forced Tool Use, falling back to text response if needed."""
        client = self._get_client()
        target_model = model_id or self.model_id
        tool_config = {
            "tools": [
                {
                    "toolSpec": {
                        "name": "submit_fact_table",
                        "description": "Submit the structured PolicyFactTable extracted from the policy notice.",
                        "inputSchema": {"json": self._tool_schema},
                    }
                }
            ],
            "toolChoice": {"tool": {"name": "submit_fact_table"}},
        }
        try:
            response = client.converse(
                modelId=target_model,
                messages=[{"role": "user", "content": [{"text": prompt}]}],
                inferenceConfig={"temperature": 0.0, "maxTokens": 4096},
                toolConfig=tool_config,
            )
        except Exception as exc:
            # Fallback if a model/provider rejects toolConfig or emits an invalid ToolUse sequence
            err_name = type(exc).__name__
            err_msg = str(exc)
            if (
                "ValidationException" in err_name
                or "ModelErrorException" in err_name
                or "toolConfig" in err_msg
                or "ToolUse" in err_msg
            ):
                schema_txt = json.dumps(self._tool_schema, ensure_ascii=False)
                return self._invoke_converse(
                    f"{prompt}\n\n[JSON Schema]\n{schema_txt}\n순수 JSON만 출력하세요.",
                    model_id=target_model,
                )
            raise

        blocks = response["output"]["message"]["content"]
        usage = response.get("usage", {})
        in_tok = int(usage.get("inputTokens", 0))
        out_tok = int(usage.get("outputTokens", 0))

        for b in blocks:
            if isinstance(b, dict) and "toolUse" in b:
                tool_input = b["toolUse"].get("input", {})
                return json.dumps(tool_input, ensure_ascii=False), in_tok, out_tok

        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        return text, in_tok, out_tok

    def summarize_baseline(self, notice_text: str) -> tuple[str, int, int, int]:
        """Single-shot unstructured summary baseline for A/B comparison."""
        prompt = (
            "아래 정책 공고문을 숏폼 영상용으로 핵심만 5~7문장으로 요약해 주세요. "
            "지원 대상, 금액, 기간, 제외 대상, 신청 방법을 포함하세요.\n\n"
            f"{notice_text}"
        )
        t0 = time.perf_counter()
        text, in_tok, out_tok = self._invoke_converse(prompt, max_tokens=1024)
        latency_ms = int((time.perf_counter() - t0) * 1000)
        return text, in_tok, out_tok, latency_ms

    def _run_single_attempt(
        self,
        notice_text: str,
        previous_violations: list[Violation],
        *,
        model_id: str,
        stage: str,
        escalated: bool,
    ) -> tuple[Optional[PolicyFactTable], list[Violation], bool, int, int, dict[str, Any]]:
        t_step = time.perf_counter()
        prompt = self.build_prompt(
            notice_text,
            previous_violations=previous_violations or None,
        )
        raw_text, in_tok, out_tok = self._invoke_structured(prompt, model_id=model_id)
        step_ms = int((time.perf_counter() - t_step) * 1000)
        cleaned = _extract_json_object(raw_text)
        try:
            table = PolicyFactTable.model_validate_json(cleaned)
        except ValidationError as exc:
            details = "; ".join(
                f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}"
                for err in exc.errors()[:5]
            )
            err_viol = [
                Violation(
                    path="$",
                    rule="schema_error",
                    detail=f"스키마 검증 실패 ({exc.error_count()}건): {details}",
                )
            ]
            span = {
                "stage": stage,
                "status": "schema_error",
                "latency_ms": step_ms,
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "model_id": model_id,
                "escalated": escalated,
            }
            return None, err_viol, False, in_tok, out_tok, span

        report = validate_fact_table(table, notice_text)
        span = {
            "stage": stage,
            "status": "passed" if report.passed else "blocked",
            "latency_ms": step_ms,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "model_id": model_id,
            "escalated": escalated,
        }
        return table, report.violations, report.passed, in_tok, out_tok, span

    def _persist_spans(
        self,
        db: Optional[EvalDatabase],
        run_id: Optional[str],
        case_id: Optional[str],
        spans: list[dict[str, Any]],
        final_model_id: str,
    ) -> None:
        if db is None or not spans:
            return
        rid = run_id or f"extract_{int(time.time() * 1000)}"
        cid = case_id or "single_notice"
        records = [
            SpanRecord(
                case_id=cid,
                stage=str(sp["stage"]),
                status=str(sp["status"]),
                latency_ms=int(sp["latency_ms"]),
                input_tokens=int(sp["input_tokens"]),
                output_tokens=int(sp["output_tokens"]),
                model_id=str(sp["model_id"]),
                escalated=bool(sp["escalated"]),
            )
            for sp in spans
        ]
        db.insert_spans(rid, records, mode="bedrock_extract", model_id=final_model_id)

    def extract_with_retry(
        self,
        notice_text: str,
        *,
        db: Optional[EvalDatabase] = None,
        run_id: Optional[str] = None,
        case_id: Optional[str] = None,
    ) -> ExtractionResult:
        """Call Bedrock, validate schema + guardrails, retry, and escalate to stronger model if needed."""
        t0 = time.perf_counter()
        total_in = 0
        total_out = 0
        previous_violations: list[Violation] = []
        initial_violations: list[Violation] = []
        last_table: Optional[PolicyFactTable] = None
        spans: list[dict[str, Any]] = []

        for attempt in range(1, self.max_retries + 2):
            table, viols, passed, in_tok, out_tok, span = self._run_single_attempt(
                notice_text,
                previous_violations,
                model_id=self.model_id,
                stage="bedrock_extract",
                escalated=False,
            )
            total_in += in_tok
            total_out += out_tok
            spans.append(span)
            if table is not None:
                last_table = table
            if passed and table is not None:
                self._persist_spans(db, run_id, case_id, spans, self.model_id)
                return ExtractionResult(
                    fact_table=table,
                    passed=True,
                    attempts=attempt,
                    violations=[],
                    initial_violations=initial_violations,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    model_id=self.model_id,
                    escalated=False,
                    spans=spans,
                )
            if attempt == 1:
                initial_violations = viols
            previous_violations = viols

        if self.escalation_model_id and self.escalation_model_id != self.model_id:
            table, viols, passed, in_tok, out_tok, span = self._run_single_attempt(
                notice_text,
                previous_violations,
                model_id=self.escalation_model_id,
                stage="bedrock_escalation",
                escalated=True,
            )
            total_in += in_tok
            total_out += out_tok
            spans.append(span)
            if table is not None:
                last_table = table
            self._persist_spans(db, run_id, case_id, spans, self.escalation_model_id)
            return ExtractionResult(
                fact_table=last_table,
                passed=passed,
                attempts=self.max_retries + 2,
                violations=[] if passed else viols,
                initial_violations=initial_violations,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                model_id=self.escalation_model_id,
                escalated=True,
                spans=spans,
            )

        self._persist_spans(db, run_id, case_id, spans, self.model_id)
        return ExtractionResult(
            fact_table=last_table,
            passed=False,
            attempts=self.max_retries + 1,
            violations=previous_violations,
            initial_violations=initial_violations,
            input_tokens=total_in,
            output_tokens=total_out,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            model_id=self.model_id,
            escalated=False,
            spans=spans,
        )
