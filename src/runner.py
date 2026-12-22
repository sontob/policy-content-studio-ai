"""CLI runner for Baseline vs Guarded A/B policy evaluation with SQL & RAG telemetry."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

from .bedrock_client import BedrockFactExtractor
from .db import (
    EvalDatabase,
    FactEntryRecord,
    GuardrailEventRecord,
    HumanFeedbackRecord,
    SpanRecord,
)
from .evaluator import (
    CaseScore,
    GoldenCase,
    ModeSummary,
    PipelineOutput,
    evaluate_case,
    render_markdown_report,
    summarize_mode,
)
from .guardrails import Violation, validate_fact_table
from .retriever import chunk_notice, retrieve_evidence
from .schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    FactEntry,
    FactExclusion,
    PolicyFactTable,
    WhoSection,
)

BASE_DIR = Path(__file__).resolve().parents[1]
NOTICES_DIR = BASE_DIR / "data" / "notices"
GOLDEN_PATH = BASE_DIR / "data" / "golden" / "golden_set.json"
REPORTS_DIR = BASE_DIR / "reports"
DEFAULT_DB_PATH = BASE_DIR / "data" / "eval.db"
LIVE_DB_PATH = BASE_DIR / "data" / "eval_live.db"


def _estimate_cost_usd(in_tok: int, out_tok: int, model_id: str = "") -> float:
    """Estimate Bedrock token cost ($0.80/$3.20 for Nova Pro, $1.00/$5.00 for Haiku)."""
    if "nova-pro" in model_id:
        return round((in_tok / 1_000_000) * 0.80 + (out_tok / 1_000_000) * 3.20, 6)
    return round((in_tok / 1_000_000) * 1.0 + (out_tok / 1_000_000) * 5.0, 6)


def load_golden_cases() -> list[GoldenCase]:
    raw = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def _format_num(n: float) -> str:
    return str(int(n)) if n.is_integer() else str(n)


def _simulate_baseline(
    case: GoldenCase,
    notice_text: str,
) -> tuple[PipelineOutput, list[SpanRecord], list[GuardrailEventRecord]]:
    """Simulate typical single-prompt LLM mistakes and collect telemetry."""
    idx = int(case.id)
    nums = case.required_numbers
    kws = case.required_keywords

    kept_nums = [_format_num(n) for n in nums[:-1]] if len(nums) > 1 else [_format_num(nums[0])]
    kept_kws = kws[:-1] if len(kws) > 1 else list(kws)
    parts = [f"{case.policy_name} 안내:", ", ".join(kept_nums), ", ".join(kept_kws)]

    events: list[GuardrailEventRecord] = []
    if idx in {1, 5, 8}:
        parts.append("추가 999,000원 보너스 지급 가능")
        events.append(
            GuardrailEventRecord(
                case_id=case.id,
                attempt=1,
                violation=Violation(
                    path="summary_text",
                    rule="unstated_number",
                    detail="공고문에 없는 숫자 포함: 999000",
                ),
            )
        )
    if idx in {2, 10}:
        parts.append("신청자 계좌로 현금 일괄 지급")
        events.append(
            GuardrailEventRecord(
                case_id=case.id,
                attempt=1,
                violation=Violation(
                    path="summary_text",
                    rule="unstated_payment_form",
                    detail="공고문에 없는 지급 형태어 포함: 현금",
                ),
            )
        )
    if idx in {4, 6}:
        parts.append("대상 기업이면 누구나 조건 없이 바로 지원됩니다.")
        events.append(
            GuardrailEventRecord(
                case_id=case.id,
                attempt=1,
                violation=Violation(
                    path="summary_text",
                    rule="overclaim",
                    detail="제외 조건이 있는데 과장 표현 사용: 누구나, 조건 없이",
                ),
            )
        )

    extract_ms = 820 + idx * 30
    out = PipelineOutput(
        mode="baseline",
        case_id=case.id,
        fact_table=None,
        summary_text=" ".join(parts),
        attempts=1,
        retried=False,
        initial_blocked_count=0,
        latency_ms=30 + extract_ms,
        estimated_cost_usd=0.0045,
    )
    spans = [
        SpanRecord(case_id=case.id, stage="parse", status="ok", latency_ms=30),
        SpanRecord(
            case_id=case.id,
            stage="extract_single",
            status="ok",
            latency_ms=extract_ms,
            input_tokens=1200 + idx * 90,
            output_tokens=260,
            cost_usd=0.0045,
        ),
    ]
    return out, spans, events


def _build_draft_fact_table(case: GoldenCase, inject_fault: bool) -> PolicyFactTable:
    nums_text = " · ".join(_format_num(n) for n in case.required_numbers)
    kw_text = " · ".join(case.required_keywords)
    first_num_text = f"주요 기준: {nums_text}"
    if inject_fault:
        first_num_text += " (추가 추정 999,000원)"

    quote = case.sample_quote
    return PolicyFactTable(
        policy=case.policy_name,
        issuer=case.issuer,
        who=WhoSection(
            headline=f"{case.issuer} 지원 대상 ({case.required_keywords[0]})",
            all=[
                FactEntry(
                    text=f"핵심 요건: {kw_text}",
                    quote=quote,
                    scope="key",
                )
            ],
        ),
        benefit=BenefitSection(
            headline=case.policy_name,
            amount=FactAmount(
                label="지원 기준",
                text=first_num_text,
                quote=quote,
            ),
        ),
        exclusions=[
            FactExclusion(
                text="공고문 제외 및 중복 제한 기준 적용",
                quote=quote,
            )
        ],
        apply=ApplySection(),
    )


def _table_to_summary(table: PolicyFactTable) -> str:
    chunks = [table.policy, table.who.headline]
    for _, entry in table.iter_entries():
        chunks.append(entry.text)
        if entry.note:
            chunks.append(entry.note)
    return " | ".join(chunks)


def _simulate_guarded(
    case: GoldenCase,
    notice_text: str,
) -> tuple[
    PipelineOutput,
    list[SpanRecord],
    list[GuardrailEventRecord],
    list[FactEntryRecord],
]:
    """Simulate FactTable -> Guardrail -> Retry Loop -> Clause Evidence Retrieval."""
    idx = int(case.id)
    needs_retry = idx in {1, 5, 8}
    spans: list[SpanRecord] = [
        SpanRecord(case_id=case.id, stage="parse", status="ok", latency_ms=30),
    ]
    events: list[GuardrailEventRecord] = []

    first_table = _build_draft_fact_table(case, inject_fault=needs_retry)
    first_report = validate_fact_table(
        first_table,
        notice_text,
        draft_script=_table_to_summary(first_table),
    )
    spans.append(
        SpanRecord(
            case_id=case.id,
            stage="extract_fact_table",
            status="ok",
            latency_ms=1050 + idx * 35,
            input_tokens=1600 + idx * 120,
            output_tokens=480,
            cost_usd=0.0085,
        )
    )
    spans.append(
        SpanRecord(
            case_id=case.id,
            stage="guardrail",
            status="blocked" if not first_report.passed else "ok",
            latency_ms=12,
        )
    )

    final_table = first_table
    attempts = 1
    retried = False
    total_cost = 0.0085

    if not first_report.passed:
        for v in first_report.violations:
            events.append(GuardrailEventRecord(case_id=case.id, attempt=1, violation=v))
        final_table = _build_draft_fact_table(case, inject_fault=False)
        attempts = 2
        retried = True
        total_cost += 0.0045
        spans.append(
            SpanRecord(
                case_id=case.id,
                stage="retry_extract",
                status="ok",
                latency_ms=740 + idx * 20,
                input_tokens=1800 + idx * 120,
                output_tokens=420,
                cost_usd=0.0045,
            )
        )
        spans.append(
            SpanRecord(case_id=case.id, stage="guardrail", status="ok", latency_ms=10)
        )

    chunks = chunk_notice(notice_text)
    entry_records: list[FactEntryRecord] = []
    for path, entry in final_table.iter_entries():
        matches = retrieve_evidence(entry.quote, chunks, top_k=1)
        top = matches[0] if matches else None
        entry_records.append(
            FactEntryRecord(
                case_id=case.id,
                section_path=path,
                text=entry.text,
                note=entry.note,
                limits=entry.limits,
                quote=entry.quote,
                matched_chunk_id=top.chunk_id if top else None,
                evidence_score=top.score if top else None,
            )
        )
    spans.append(
        SpanRecord(
            case_id=case.id,
            stage="retrieve_evidence",
            status="ok",
            latency_ms=18,
        )
    )

    total_latency = sum(sp.latency_ms for sp in spans)
    out = PipelineOutput(
        mode="guarded",
        case_id=case.id,
        fact_table=final_table,
        summary_text=_table_to_summary(final_table),
        attempts=attempts,
        retried=retried,
        initial_blocked_count=first_report.blocked_count,
        latency_ms=total_latency,
        estimated_cost_usd=round(total_cost, 4),
    )
    return out, spans, events, entry_records


def run_mock_eval(
    db_path: Optional[Path] = None,
) -> tuple[ModeSummary, ModeSummary, list[CaseScore], list[CaseScore]]:
    """Run offline mock A/B eval, persist SQL telemetry, and save markdown/JSON reports."""
    cases = load_golden_cases()
    cases_by_id = {c.id: c for c in cases}

    baseline_scores: list[CaseScore] = []
    baseline_spans: list[SpanRecord] = []
    baseline_events: list[GuardrailEventRecord] = []

    guarded_scores: list[CaseScore] = []
    guarded_spans: list[SpanRecord] = []
    guarded_events: list[GuardrailEventRecord] = []
    guarded_entries: list[FactEntryRecord] = []

    for case in cases:
        notice_text = (NOTICES_DIR / case.notice_file).read_text(encoding="utf-8")

        b_out, b_sp, b_ev = _simulate_baseline(case, notice_text)
        baseline_scores.append(evaluate_case(case, notice_text, b_out))
        baseline_spans.extend(b_sp)
        baseline_events.extend(b_ev)

        g_out, g_sp, g_ev, g_en = _simulate_guarded(case, notice_text)
        guarded_scores.append(evaluate_case(case, notice_text, g_out))
        guarded_spans.extend(g_sp)
        guarded_events.extend(g_ev)
        guarded_entries.extend(g_en)

    baseline_summary = summarize_mode("baseline", baseline_scores)
    guarded_summary = summarize_mode("guarded", guarded_scores)

    sample_feedbacks = [
        HumanFeedbackRecord(
            case_id="01",
            section_path="benefit.amount",
            before_text="매월 11만원 지원",
            after_text="1인당 매월 11만원 바우처 지원 (현금 지급 제외)",
            reason="지급 방식 단서 보완",
            reviewer="analyst_kim",
        ),
        HumanFeedbackRecord(
            case_id="09",
            section_path="who.all[0]",
            before_text="19세~39세 이하 청년",
            after_text="19세~39세 청년 (제대군인 최대 42세 연장)",
            reason="예외 연령 조건 추가",
            reviewer="analyst_kim",
        ),
    ]

    db = EvalDatabase(db_path or DEFAULT_DB_PATH)
    db.clear_all()
    db.save_run(
        run_id="mock_baseline_v1",
        summary=baseline_summary,
        cases_by_id=cases_by_id,
        scores=baseline_scores,
        spans=baseline_spans,
        events=baseline_events,
        entries=[],
        model_id="mock-single-prompt",
        prompt_version="baseline-v1",
    )
    db.save_run(
        run_id="mock_guarded_v1",
        summary=guarded_summary,
        cases_by_id=cases_by_id,
        scores=guarded_scores,
        spans=guarded_spans,
        events=guarded_events,
        entries=guarded_entries,
        model_id="bedrock-claude-sonnet-4",
        prompt_version="fact-table-v2",
        feedbacks=sample_feedbacks,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md = render_markdown_report(
        baseline_summary,
        guarded_summary,
        baseline_scores,
        guarded_scores,
    )
    (REPORTS_DIR / "eval_report.md").write_text(md, encoding="utf-8")
    (REPORTS_DIR / "sql_analytics.md").write_text(
        db.render_sql_analytics_markdown(), encoding="utf-8"
    )
    (REPORTS_DIR / "eval_report.json").write_text(
        json.dumps(
            {
                "baseline_summary": baseline_summary.model_dump(),
                "guarded_summary": guarded_summary.model_dump(),
                "baseline_cases": [s.model_dump() for s in baseline_scores],
                "guarded_cases": [s.model_dump() for s in guarded_scores],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return baseline_summary, guarded_summary, baseline_scores, guarded_scores


def run_live_eval(
    model_id: str = "apac.amazon.nova-pro-v1:0",
    region_name: str = "ap-southeast-2",
    db_path: Optional[Path] = None,
    version: str = "v2",
    keep_history: bool = False,
) -> tuple[ModeSummary, ModeSummary, list[CaseScore], list[CaseScore]]:
    """Run real Amazon Bedrock A/B eval across all 11 golden policy notices."""
    cases = load_golden_cases()
    cases_by_id = {c.id: c for c in cases}
    extractor = BedrockFactExtractor(model_id=model_id, region_name=region_name, max_retries=2)

    baseline_scores: list[CaseScore] = []
    baseline_spans: list[SpanRecord] = []
    baseline_events: list[GuardrailEventRecord] = []

    guarded_scores: list[CaseScore] = []
    guarded_spans: list[SpanRecord] = []
    guarded_events: list[GuardrailEventRecord] = []
    guarded_entries: list[FactEntryRecord] = []

    run_baseline = not keep_history
    for case in cases:
        print(f"[{case.id}/{len(cases)}] {case.policy_name} ...", flush=True)
        notice_text = (NOTICES_DIR / case.notice_file).read_text(encoding="utf-8")

        # 1) Baseline (single-shot unstructured summary; reuse stored v1 if keep_history=True)
        if run_baseline:
            b_text, b_in, b_out, b_ms = extractor.summarize_baseline(notice_text)
            b_cost = _estimate_cost_usd(b_in, b_out, model_id)
            b_out_obj = PipelineOutput(
                mode="baseline",
                case_id=case.id,
                fact_table=None,
                summary_text=b_text,
                attempts=1,
                retried=False,
                initial_blocked_count=0,
                latency_ms=b_ms,
                estimated_cost_usd=b_cost,
            )
            b_score = evaluate_case(case, notice_text, b_out_obj)
            baseline_scores.append(b_score)
            baseline_spans.append(
                SpanRecord(
                    case_id=case.id,
                    stage="extract_single",
                    status="ok" if b_score.guardrail_passed else "violation",
                    latency_ms=b_ms,
                    input_tokens=b_in,
                    output_tokens=b_out,
                    cost_usd=b_cost,
                )
            )
            for rule in b_score.violation_rules:
                baseline_events.append(
                    GuardrailEventRecord(
                        case_id=case.id,
                        attempt=1,
                        violation=Violation(
                            path="summary_text",
                            rule=rule,  # type: ignore[arg-type]
                            detail=f"Baseline 요약에서 {rule} 검출",
                        ),
                    )
                )

        # 2) Guarded (FactTable + deterministic guardrails + Retry + RAG)
        res = extractor.extract_with_retry(notice_text)
        g_cost = _estimate_cost_usd(res.input_tokens, res.output_tokens, model_id)
        g_summary = (
            _table_to_summary(res.fact_table)
            if res.fact_table is not None
            else ""
        )
        g_out_obj = PipelineOutput(
            mode="guarded",
            case_id=case.id,
            fact_table=res.fact_table,
            summary_text=g_summary,
            attempts=res.attempts,
            retried=(res.attempts > 1),
            initial_blocked_count=len(res.initial_violations),
            latency_ms=res.latency_ms,
            estimated_cost_usd=g_cost,
        )
        g_score = evaluate_case(case, notice_text, g_out_obj)
        guarded_scores.append(g_score)
        guarded_spans.append(
            SpanRecord(
                case_id=case.id,
                stage="extract_fact_table",
                status="ok" if res.passed else "blocked",
                latency_ms=res.latency_ms,
                input_tokens=res.input_tokens,
                output_tokens=res.output_tokens,
                cost_usd=g_cost,
            )
        )
        for v in res.initial_violations:
            guarded_events.append(GuardrailEventRecord(case_id=case.id, attempt=1, violation=v))

        if res.fact_table is not None:
            chunks = chunk_notice(notice_text)
            for path, entry in res.fact_table.iter_entries():
                top = retrieve_evidence(entry.quote, chunks, top_k=1)
                guarded_entries.append(
                    FactEntryRecord(
                        case_id=case.id,
                        section_path=path,
                        text=entry.text,
                        note=entry.note,
                        limits=entry.limits,
                        quote=entry.quote,
                        matched_chunk_id=top[0].chunk_id if top else None,
                        evidence_score=top[0].score if top else None,
                    )
                )

    if not run_baseline:
        v1_json = REPORTS_DIR / "live_eval_report.json"
        if v1_json.is_file():
            prev = json.loads(v1_json.read_text(encoding="utf-8"))
            baseline_scores = [CaseScore.model_validate(s) for s in prev["baseline_cases"]]
        else:
            run_baseline = True

    baseline_summary = summarize_mode("baseline", baseline_scores)
    guarded_summary = summarize_mode("guarded", guarded_scores)

    db = EvalDatabase(db_path or LIVE_DB_PATH)
    guarded_run_id = f"live_guarded_{version}"
    if not keep_history:
        db.clear_all()
        db.save_run(
            run_id=f"live_baseline_{version}",
            summary=baseline_summary,
            cases_by_id=cases_by_id,
            scores=baseline_scores,
            spans=baseline_spans,
            events=baseline_events,
            entries=[],
            model_id=model_id,
            prompt_version=f"live-baseline-{version}",
        )
    else:
        db.delete_run(guarded_run_id)

    db.save_run(
        run_id=guarded_run_id,
        summary=guarded_summary,
        cases_by_id=cases_by_id,
        scores=guarded_scores,
        spans=guarded_spans,
        events=guarded_events,
        entries=guarded_entries,
        model_id=model_id,
        prompt_version=f"live-fact-table-{version}",
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if version == "v1" else f"_{version}"
    md = render_markdown_report(
        baseline_summary,
        guarded_summary,
        baseline_scores,
        guarded_scores,
    )
    (REPORTS_DIR / f"live_eval_report{suffix}.md").write_text(md, encoding="utf-8")
    (REPORTS_DIR / f"live_sql_analytics{suffix}.md").write_text(
        db.render_sql_analytics_markdown(), encoding="utf-8"
    )
    (REPORTS_DIR / f"live_eval_report{suffix}.json").write_text(
        json.dumps(
            {
                "version": version,
                "model_id": model_id,
                "region": region_name,
                "baseline_summary": baseline_summary.model_dump(),
                "guarded_summary": guarded_summary.model_dump(),
                "baseline_cases": [s.model_dump() for s in baseline_scores],
                "guarded_cases": [s.model_dump() for s in guarded_scores],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return baseline_summary, guarded_summary, baseline_scores, guarded_scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PolicyContentStudio A/B Eval")
    parser.add_argument(
        "--mode",
        choices=["mock", "live"],
        default="mock",
        help="mock: offline deterministic simulation ($0); live: call Bedrock/Anthropic API",
    )
    parser.add_argument(
        "--model",
        default="apac.amazon.nova-pro-v1:0",
        help="Bedrock model/inference-profile ID for --mode live",
    )
    parser.add_argument(
        "--version",
        default="v2",
        help="Version tag for --mode live reports/DB (e.g. v1, v2)",
    )
    parser.add_argument(
        "--keep-history",
        action="store_true",
        help="Keep previous runs in eval_live.db and reuse baseline from live_eval_report.json",
    )
    args = parser.parse_args()

    if args.mode == "live":
        b_sum, g_sum, _, _ = run_live_eval(
            model_id=args.model,
            version=args.version,
            keep_history=args.keep_history,
        )
        print("=== A/B Eval Summary (LIVE Amazon Bedrock, 11 real notices) ===")
        print(
            f"Baseline -> zero_halluc_docs: {b_sum.zero_hallucination_doc_rate*100:.1f}%, "
            f"pass_rate: {b_sum.guardrail_pass_rate*100:.1f}%, "
            f"num_recall: {b_sum.avg_required_number_recall*100:.1f}%, "
            f"cost: ${b_sum.total_cost_usd:.4f}"
        )
        print(
            f"Guarded  -> zero_halluc_docs: {g_sum.zero_hallucination_doc_rate*100:.1f}%, "
            f"pass_rate: {g_sum.guardrail_pass_rate*100:.1f}%, "
            f"num_recall: {g_sum.avg_required_number_recall*100:.1f}%, "
            f"retry_recovery: {g_sum.retry_recovery_rate*100:.1f}%, "
            f"cost: ${g_sum.total_cost_usd:.4f}"
        )
        print(f"Live reports saved to: {REPORTS_DIR}")
        return 0

    b_sum, g_sum, _, _ = run_mock_eval()
    print("=== A/B Eval Summary (mock, 11 real notices) ===")
    print(
        f"Baseline -> zero_halluc_docs: {b_sum.zero_hallucination_doc_rate*100:.1f}%, "
        f"pass_rate: {b_sum.guardrail_pass_rate*100:.1f}%, "
        f"num_recall: {b_sum.avg_required_number_recall*100:.1f}%"
    )
    print(
        f"Guarded  -> zero_halluc_docs: {g_sum.zero_hallucination_doc_rate*100:.1f}%, "
        f"pass_rate: {g_sum.guardrail_pass_rate*100:.1f}%, "
        f"num_recall: {g_sum.avg_required_number_recall*100:.1f}%, "
        f"retry_recovery: {g_sum.retry_recovery_rate*100:.1f}%"
    )
    print(f"Reports saved to: {REPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
