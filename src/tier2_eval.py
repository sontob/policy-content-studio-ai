"""Tier 2 Recall & Grounding evaluation on stratified Holdout notices."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from .bedrock_client import BedrockFactExtractor
from .corpus_eval import (
    CORPUS_NOTICES_DIR,
    REPORTS_DIR,
    _estimate_cost_usd,
    _extract_with_backoff,
)
from .evaluator import (
    CaseScore,
    GoldenCase,
    ModeSummary,
    PipelineOutput,
    _compact,
    evaluate_case,
    summarize_mode,
)
from .guardrails import extract_number_values
from .schema import FactAmount, FactChannel, FactTier, PolicyFactTable

BASE_DIR = Path(__file__).resolve().parents[1]
TIER2_GOLDEN_PATH = BASE_DIR / "data" / "golden" / "holdout_tier2_golden.json"


class Tier2CaseDetail(BaseModel):
    score: CaseScore
    category: str
    missed_numbers: list[float] = Field(default_factory=list)
    missed_keywords: list[str] = Field(default_factory=list)
    sample_extracted: list[str] = Field(default_factory=list)


class Tier2Report(BaseModel):
    version: str
    model_id: str
    summary: ModeSummary
    cases: list[Tier2CaseDetail]


def fact_table_to_summary_text(fact_table: Optional[PolicyFactTable]) -> str:
    """Render extracted structured facts (excluding raw quotes) for honest Recall evaluation."""
    if fact_table is None:
        return ""
    lines: list[str] = [fact_table.policy]
    if fact_table.issuer:
        lines.append(fact_table.issuer)
    lines.append(fact_table.who.headline)
    if fact_table.benefit.headline:
        lines.append(fact_table.benefit.headline)

    for _, entry in fact_table.iter_entries():
        parts: list[str] = []
        if isinstance(entry, FactAmount):
            parts.append(entry.label)
        elif isinstance(entry, FactTier):
            parts.append(entry.who)
        parts.append(entry.text)
        if entry.note:
            parts.append(entry.note)
        if isinstance(entry, FactChannel) and entry.address:
            parts.append(entry.address)
        lines.append(" ".join(parts))
    return "\n".join(lines)


def load_tier2_golden(golden_path: Path = TIER2_GOLDEN_PATH) -> list[GoldenCase]:
    raw = json.loads(golden_path.read_text(encoding="utf-8"))
    return [GoldenCase.model_validate(item) for item in raw]


def _evaluate_tier2_one(
    case: GoldenCase,
    model_id: str,
    notices_dir: Path,
    extractor_factory: Optional[Callable[[], BedrockFactExtractor]],
) -> Tier2CaseDetail:
    notice_text = (notices_dir / case.notice_file).read_text(encoding="utf-8")
    extractor = (
        extractor_factory()
        if extractor_factory is not None
        else BedrockFactExtractor(model_id=model_id, max_retries=2)
    )
    res = _extract_with_backoff(extractor, notice_text)
    summary_text = fact_table_to_summary_text(res.fact_table)

    output = PipelineOutput(
        mode="guarded",
        case_id=case.id,
        fact_table=res.fact_table,
        summary_text=summary_text,
        attempts=res.attempts,
        retried=res.attempts > 1,
        initial_blocked_count=len(res.initial_violations),
        latency_ms=res.latency_ms,
        estimated_cost_usd=_estimate_cost_usd(res.input_tokens, res.output_tokens, model_id),
    )
    score = evaluate_case(case, notice_text, output)

    out_nums = extract_number_values(summary_text)
    missed_numbers = [n for n in case.required_numbers if n not in out_nums]
    compact_out = _compact(summary_text)
    missed_keywords = [kw for kw in case.required_keywords if _compact(kw) not in compact_out]

    samples: list[str] = []
    if res.fact_table is not None:
        for path, entry in res.fact_table.iter_entries()[:4]:
            samples.append(f"`{path}`: {entry.text}")

    return Tier2CaseDetail(
        score=score,
        category=case.category,
        missed_numbers=missed_numbers,
        missed_keywords=missed_keywords,
        sample_extracted=samples,
    )


def _fmt_num(n: float) -> str:
    return str(int(n)) if n.is_integer() else str(n)


def _render_tier2_markdown(report: Tier2Report) -> str:
    s = report.summary
    pct = lambda v: f"{(v or 0.0) * 100:.1f}%"
    lines = [
        f"# Tier 2 Holdout 정밀·재현율(Recall) 검증 리포트 ({report.version})",
        "",
        f"- **모델**: `{report.model_id}`",
        f"- **대상 건수**: Holdout 층화 표본 **{s.case_count}편** (비순환 원문 기준 정답지)",
        "",
        "## 1. 정밀도(안전성) vs 재현율(누락 방지) 요약",
        "",
        "| 지표 구분 | 항목 | 실측 결과 | 의미 |",
        "| --- | --- | :---: | --- |",
        f"| **정밀도/안전성** | 가짜 숫자 0% 문서 비율 (`zero_hallucination_doc_rate`) | **{pct(s.zero_hallucination_doc_rate)}** | 원문에 없는 숫자 생성 여부 |",
        f"| **정밀도/안전성** | 100% 원문 인용 문서 비율 (`strict_quote_doc_rate`) | **{pct(s.strict_quote_doc_rate)}** | 모든 항목의 원문 근거 매칭 |",
        f"| **정밀도/안전성** | 가드레일 자동 통과율 (`guardrail_pass_rate`) | **{pct(s.guardrail_pass_rate)}** | 자동 검증 최종 통과 |",
        f"| **재현율(누락 방지)** | **핵심 숫자 재현율 (`avg_required_number_recall`)** | **{pct(s.avg_required_number_recall)}** | 원문 핵심 숫자(금액·연령·기한) 반영률 |",
        f"| **재현율(누락 방지)** | **핵심 키워드 재현율 (`avg_required_keyword_recall`)** | **{pct(s.avg_required_keyword_recall)}** | 원문 핵심 대상·방식 키워드 반영률 |",
        f"| **운영 지표** | 재시도 복구율 / 평균 지연 / 총 비용 | **{pct(s.retry_recovery_rate)}** / {s.avg_latency_ms:.0f} ms / `${s.total_cost_usd:.4f}` | 실운영 효율 |",
        "",
        "## 2. 건별 상세 결과 (12편)",
        "",
        "| ID | 분야 | 공고명 | 숫자 Recall | 키워드 Recall | 가드레일 | 누락 항목 |",
        "| --- | --- | --- | :---: | :---: | :---: | --- |",
    ]
    for d in report.cases:
        sc = d.score
        missed_parts: list[str] = []
        if d.missed_numbers:
            missed_parts.append("숫자: " + ", ".join(_fmt_num(x) for x in d.missed_numbers))
        if d.missed_keywords:
            missed_parts.append("키워드: " + ", ".join(d.missed_keywords))
        missed_str = " / ".join(missed_parts) if missed_parts else "-"
        status = "PASS" if sc.guardrail_passed else f"BLOCK({','.join(sc.violation_rules)})"
        lines.append(
            f"| {sc.case_id} | {d.category} | {sc.policy_name[:28]} | "
            f"{pct(sc.required_number_recall)} | {pct(sc.required_keyword_recall)} | "
            f"{status} | {missed_str} |"
        )

    lines.extend(["", "## 3. 사람 검수(Human-in-the-Loop) 대표 3건 스팟 체크", ""])
    spot_indices = [0, min(6, len(report.cases) - 1), min(8, len(report.cases) - 1)]
    seen: set[int] = set()
    for idx in spot_indices:
        if idx in seen or idx >= len(report.cases):
            continue
        seen.add(idx)
        d = report.cases[idx]
        lines.append(f"### {d.score.case_id} · {d.score.policy_name}")
        for sample in d.sample_extracted:
            lines.append(f"- {sample}")
        lines.append("")

    return "\n".join(lines)


def run_tier2_eval(
    workers: int = 4,
    version: str = "v1",
    model_id: str = "apac.amazon.nova-pro-v1:0",
    golden_path: Path = TIER2_GOLDEN_PATH,
    notices_dir: Path = CORPUS_NOTICES_DIR,
    reports_dir: Path = REPORTS_DIR,
    extractor_factory: Optional[Callable[[], BedrockFactExtractor]] = None,
) -> Tier2Report:
    cases = load_tier2_golden(golden_path)
    details_by_id: dict[str, Tier2CaseDetail] = {}

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        future_map = {
            pool.submit(_evaluate_tier2_one, c, model_id, notices_dir, extractor_factory): c.id
            for c in cases
        }
        for done_idx, future in enumerate(as_completed(future_map), start=1):
            detail = future.result()
            details_by_id[detail.score.case_id] = detail
            sc = detail.score
            print(
                f"[{done_idx}/{len(cases)}] {sc.case_id} -> "
                f"num_recall={sc.required_number_recall:.0%} | kw_recall={sc.required_keyword_recall:.0%} | "
                f"guardrail={'PASS' if sc.guardrail_passed else 'FAIL'}"
            )

    ordered = [details_by_id[c.id] for c in cases]
    summary = summarize_mode("guarded", [d.score for d in ordered])
    report = Tier2Report(
        version=version,
        model_id=model_id,
        summary=summary,
        cases=ordered,
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"tier2_holdout_recall_{version}.json"
    md_path = reports_dir / f"tier2_holdout_recall_{version}.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(_render_tier2_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Tier 2 Recall & Grounding eval on Holdout.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--model-id", default="apac.amazon.nova-pro-v1:0")
    args = parser.parse_args()

    report = run_tier2_eval(
        workers=args.workers,
        version=args.version,
        model_id=args.model_id,
    )
    s = report.summary
    print(
        f"\n=== Tier 2 (holdout · {report.version}, n={s.case_count}) ===\n"
        f"zero_halluc={s.zero_hallucination_doc_rate * 100:.1f}% | "
        f"num_recall={s.avg_required_number_recall * 100:.1f}% | "
        f"kw_recall={s.avg_required_keyword_recall * 100:.1f}% | "
        f"guardrail_pass={s.guardrail_pass_rate * 100:.1f}% | "
        f"cost=${s.total_cost_usd:.4f}"
    )


if __name__ == "__main__":
    main()
