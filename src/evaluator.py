"""Quantitative evaluation engine for policy fact extraction and guardrails."""

from __future__ import annotations

import re
from typing import Optional

from pydantic import BaseModel, Field

from .guardrails import (
    OVERCLAIM_PATTERNS,
    extract_number_values,
    find_unstated_payment_forms,
    quote_in_notice,
    validate_fact_table,
)
from .schema import PolicyFactTable


class GoldenCase(BaseModel):
    id: str
    notice_file: str
    policy_name: str
    issuer: str
    category: str
    required_numbers: list[float]
    required_keywords: list[str]
    has_exclusions: bool = True
    sample_quote: str


class PipelineOutput(BaseModel):
    mode: str
    case_id: str
    fact_table: Optional[PolicyFactTable] = None
    summary_text: str
    attempts: int = 1
    retried: bool = False
    initial_blocked_count: int = 0
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0


class CaseScore(BaseModel):
    case_id: str
    policy_name: str
    mode: str
    numeric_hallucination_rate: float
    zero_hallucination: bool
    required_number_recall: float
    required_keyword_recall: float
    quote_grounding_rate: Optional[float] = None
    strict_quote_grounded: Optional[bool] = None
    guardrail_passed: bool
    violation_rules: list[str] = Field(default_factory=list)
    attempts: int = 1
    recovered_by_retry: bool = False
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0


class ModeSummary(BaseModel):
    mode: str
    case_count: int
    zero_hallucination_doc_rate: float
    strict_quote_doc_rate: Optional[float] = None
    avg_numeric_hallucination_rate: float
    avg_required_number_recall: float
    avg_required_keyword_recall: float
    avg_quote_grounding_rate: Optional[float] = None
    guardrail_pass_rate: float
    retry_recovery_rate: float
    avg_latency_ms: float
    total_cost_usd: float


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def evaluate_case(
    case: GoldenCase,
    notice_text: str,
    output: PipelineOutput,
) -> CaseScore:
    """Score a single pipeline output against a golden ground-truth case."""
    notice_numbers = extract_number_values(notice_text)
    out_numbers = extract_number_values(output.summary_text)

    if out_numbers:
        hallucinated = [n for n in out_numbers if n not in notice_numbers]
        numeric_hallucination_rate = len(hallucinated) / len(out_numbers)
    else:
        numeric_hallucination_rate = 0.0

    if case.required_numbers:
        matched_nums = [n for n in case.required_numbers if n in out_numbers]
        required_number_recall = len(matched_nums) / len(case.required_numbers)
    else:
        required_number_recall = 1.0

    compact_out = _compact(output.summary_text)
    if case.required_keywords:
        matched_kw = [kw for kw in case.required_keywords if _compact(kw) in compact_out]
        required_keyword_recall = len(matched_kw) / len(case.required_keywords)
    else:
        required_keyword_recall = 1.0

    violation_rules: list[str] = []
    quote_grounding_rate: Optional[float] = None

    if output.mode == "guarded" and (output.fact_table is None or not output.summary_text.strip()):
        guardrail_passed = False
        zero_hallucination = False
        violation_rules = ["schema_error"]
        quote_grounding_rate = 0.0
    elif output.fact_table is not None:
        report = validate_fact_table(
            output.fact_table,
            notice_text,
            draft_script=output.summary_text,
        )
        entries = output.fact_table.iter_entries()
        if entries:
            grounded = sum(1 for _, e in entries if quote_in_notice(e.quote, notice_text))
            quote_grounding_rate = grounded / len(entries)
        else:
            quote_grounding_rate = 0.0
        guardrail_passed = report.passed
        zero_hallucination = numeric_hallucination_rate == 0.0
        violation_rules = sorted({v.rule for v in report.violations})
    else:
        if numeric_hallucination_rate > 0:
            violation_rules.append("unstated_number")
        if find_unstated_payment_forms(output.summary_text, notice_text):
            violation_rules.append("unstated_payment_form")
        if case.has_exclusions:
            norm_out = re.sub(r"\s+", " ", output.summary_text)
            if any(p in norm_out for p in OVERCLAIM_PATTERNS):
                violation_rules.append("overclaim")
        guardrail_passed = len(violation_rules) == 0
        zero_hallucination = numeric_hallucination_rate == 0.0

    recovered = bool(
        output.retried and output.initial_blocked_count > 0 and guardrail_passed
    )

    return CaseScore(
        case_id=case.id,
        policy_name=case.policy_name,
        mode=output.mode,
        numeric_hallucination_rate=round(numeric_hallucination_rate, 4),
        zero_hallucination=zero_hallucination,
        required_number_recall=round(required_number_recall, 4),
        required_keyword_recall=round(required_keyword_recall, 4),
        quote_grounding_rate=(
            round(quote_grounding_rate, 4) if quote_grounding_rate is not None else None
        ),
        strict_quote_grounded=(
            (quote_grounding_rate == 1.0) if quote_grounding_rate is not None else None
        ),
        guardrail_passed=guardrail_passed,
        violation_rules=violation_rules,
        attempts=output.attempts,
        recovered_by_retry=recovered,
        latency_ms=output.latency_ms,
        estimated_cost_usd=round(output.estimated_cost_usd, 4),
    )


def summarize_mode(mode: str, scores: list[CaseScore]) -> ModeSummary:
    """Aggregate case-level scores into mode-level summary metrics."""
    n = len(scores)
    if n == 0:
        raise ValueError("scores must not be empty")

    quote_rates = [s.quote_grounding_rate for s in scores if s.quote_grounding_rate is not None]
    strict_quotes = [s.strict_quote_grounded for s in scores if s.strict_quote_grounded is not None]
    retried_cases = [s for s in scores if s.attempts > 1]
    recovered_cases = [s for s in scores if s.recovered_by_retry]

    return ModeSummary(
        mode=mode,
        case_count=n,
        zero_hallucination_doc_rate=round(
            sum(1 for s in scores if s.zero_hallucination) / n, 4
        ),
        strict_quote_doc_rate=(
            round(sum(1 for q in strict_quotes if q) / len(strict_quotes), 4)
            if strict_quotes
            else None
        ),
        avg_numeric_hallucination_rate=round(
            sum(s.numeric_hallucination_rate for s in scores) / n, 4
        ),
        avg_required_number_recall=round(
            sum(s.required_number_recall for s in scores) / n, 4
        ),
        avg_required_keyword_recall=round(
            sum(s.required_keyword_recall for s in scores) / n, 4
        ),
        avg_quote_grounding_rate=(
            round(sum(quote_rates) / len(quote_rates), 4) if quote_rates else None
        ),
        guardrail_pass_rate=round(
            sum(1 for s in scores if s.guardrail_passed) / n, 4
        ),
        retry_recovery_rate=(
            round(len(recovered_cases) / len(retried_cases), 4) if retried_cases else 0.0
        ),
        avg_latency_ms=round(sum(s.latency_ms for s in scores) / n, 1),
        total_cost_usd=round(sum(s.estimated_cost_usd for s in scores), 4),
    )


def _pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.1f}%"


def render_markdown_report(
    baseline: ModeSummary,
    guarded: ModeSummary,
    baseline_cases: list[CaseScore],
    guarded_cases: list[CaseScore],
) -> str:
    """Render an A/B comparison report suitable for portfolio documentation."""
    lines: list[str] = [
        "# 정책 공고 추출 · 가드레일 정량 평가(Eval) 보고서",
        "",
        f"- **평가 대상 데이터셋**: 실제 정책 공고문 {guarded.case_count}편 (`golden_set.json`)",
        "- **비교 대상**: `Baseline (단일 프롬프트 요약)` vs `Guarded (FactTable + 결정론적 가드레일 + Retry 루프)`",
        "",
        "## 1. A/B 정량 지표 비교표",
        "",
        "### 1-1. 핵심 합격 지표 (불연속 · Fail-closed: 단 1건의 오류도 탈락)",
        "",
        "| 평가 지표 | Baseline (단순 호출) | Guarded (가드레일 + Retry) | 개선 효과 |",
        "| --- | :---: | :---: | :---: |",
        f"| **무결점 문서 비율 (가짜 숫자 0건)** | {_pct(baseline.zero_hallucination_doc_rate)} | **{_pct(guarded.zero_hallucination_doc_rate)}** | +{(guarded.zero_hallucination_doc_rate - baseline.zero_hallucination_doc_rate) * 100:.1f}%p |",
        f"| **근거 100% 일치 문서 비율** | {_pct(baseline.strict_quote_doc_rate)} | **{_pct(guarded.strict_quote_doc_rate)}** | 구조화 인용 전수 검증 |",
        f"| **가드레일 최종 통과율** | {_pct(baseline.guardrail_pass_rate)} | **{_pct(guarded.guardrail_pass_rate)}** | +{(guarded.guardrail_pass_rate - baseline.guardrail_pass_rate) * 100:.1f}%p |",
        f"| **재시도 자동 복구율** | - | **{_pct(guarded.retry_recovery_rate)}** | 1차 차단 후 자동 보정 |",
        "",
        "### 1-2. 보조 진단 지표 (연속 % · 개발 개선 추적용)",
        "",
        "| 평가 지표 | Baseline (단순 호출) | Guarded (가드레일 + Retry) | 비고 |",
        "| --- | :---: | :---: | --- |",
        f"| **항목 단위 수치 환각률** (낮을수록 좋음) | {_pct(baseline.avg_numeric_hallucination_rate)} | **{_pct(guarded.avg_numeric_hallucination_rate)}** | -{(baseline.avg_numeric_hallucination_rate - guarded.avg_numeric_hallucination_rate) * 100:.1f}%p |",
        f"| **필수 숫자 재현율 (Recall)** | {_pct(baseline.avg_required_number_recall)} | **{_pct(guarded.avg_required_number_recall)}** | +{(guarded.avg_required_number_recall - baseline.avg_required_number_recall) * 100:.1f}%p |",
        f"| **필수 조건 키워드 재현율** | {_pct(baseline.avg_required_keyword_recall)} | **{_pct(guarded.avg_required_keyword_recall)}** | +{(guarded.avg_required_keyword_recall - baseline.avg_required_keyword_recall) * 100:.1f}%p |",
        f"| **평균 지연 시간 / 총 비용** | {baseline.avg_latency_ms:.0f} ms / `${baseline.total_cost_usd:.4f}` | {guarded.avg_latency_ms:.0f} ms / `${guarded.total_cost_usd:.4f}` | 검증 오버헤드 반영 |",
        "",
        "## 2. 공고별 상세 결과",
        "",
        "| ID | 정책명 | Baseline 위반 유형 | Baseline 숫자 재현율 | Guarded 시도 횟수 | Guarded 결과 |",
        "| :---: | --- | --- | :---: | :---: | :---: |",
    ]

    for b, g in zip(baseline_cases, guarded_cases):
        b_viol = ", ".join(b.violation_rules) if b.violation_rules else "없음"
        g_status = "PASS (재시도 복구)" if g.recovered_by_retry else ("PASS" if g.guardrail_passed else "FAIL")
        lines.append(
            f"| {b.case_id} | {b.policy_name} | `{b_viol}` | {_pct(b.required_number_recall)} | {g.attempts}회 | **{g_status}** |"
        )

    lines.append("")
    return "\n".join(lines)
