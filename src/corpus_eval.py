"""Parallel Tier 1 large-scale evaluation runner with explicit pre-registered SLO targets."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel, Field

from .bedrock_client import BedrockFactExtractor, ExtractionResult
from .guardrails import extract_number_values

BASE_DIR = Path(__file__).resolve().parents[1]
CORPUS_DIR = BASE_DIR / "data" / "corpus"
CORPUS_NOTICES_DIR = CORPUS_DIR / "notices"
REPORTS_DIR = BASE_DIR / "reports"

# Pre-registered Service Level Objectives (SLO)
SLO_TARGETS = {
    "max_passed_leak_rate": 0.0,         # 0.0% unstated numbers in passed/shipped outputs
    "max_final_halluc_block_rate": 0.02, # <= 2.0% final blocks due to unstated_number
    "min_guardrail_pass_rate": 0.90,     # >= 90.0% automated pass rate
}


class Tier1CaseResult(BaseModel):
    case_id: str
    title: str
    category: str
    source: str
    passed: bool
    attempts: int
    retried: bool
    recovered_by_retry: bool
    passed_with_leak: bool = False
    final_violation_rules: list[str] = Field(default_factory=list)
    initial_violation_rules: list[str] = Field(default_factory=list)
    sample_violation_detail: Optional[str] = None
    entry_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    estimated_cost_usd: float = 0.0


class Tier1Summary(BaseModel):
    split: str
    version: str
    model_id: str
    total: int
    passed_count: int
    blocked_count: int
    first_pass_count: int
    retried_count: int
    recovered_count: int
    passed_doc_leak_rate: float
    final_hallucination_block_rate: float
    guardrail_pass_rate: float
    retry_recovery_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_cost_usd: float
    slo_checks: dict[str, bool]
    slo_passed: bool
    rule_counts: dict[str, int] = Field(default_factory=dict)


def _estimate_cost_usd(in_tok: int, out_tok: int, model_id: str) -> float:
    if "nova-pro" in model_id:
        return round((in_tok / 1_000_000) * 0.80 + (out_tok / 1_000_000) * 3.20, 6)
    return round((in_tok / 1_000_000) * 1.0 + (out_tok / 1_000_000) * 5.0, 6)


def _extract_with_backoff(
    extractor: BedrockFactExtractor,
    notice_text: str,
) -> ExtractionResult:
    """Retry on transient Bedrock throttling with exponential backoff."""
    delays = (2.0, 4.0, 8.0)
    for idx in range(len(delays) + 1):
        try:
            return extractor.extract_with_retry(notice_text)
        except Exception as exc:
            msg = f"{type(exc).__name__} {exc}"
            if idx < len(delays) and ("Throttling" in msg or "TooManyRequests" in msg):
                time.sleep(delays[idx])
                continue
            raise
    raise RuntimeError("unreachable")


def _independent_leak_check(res: ExtractionResult, notice_text: str) -> bool:
    """Independent double-check: verify no unstated number exists in a passed FactTable."""
    if not res.passed or res.fact_table is None:
        return False
    notice_nums = extract_number_values(notice_text)
    for _, entry in res.fact_table.iter_entries():
        combined = entry.text if not entry.note else f"{entry.text} {entry.note}"
        if any(n not in notice_nums for n in extract_number_values(combined)):
            return True
    return False


def _evaluate_one(
    item: dict[str, object],
    model_id: str,
    extractor_factory: Optional[Callable[[], BedrockFactExtractor]],
) -> Tier1CaseResult:
    notice_text = (CORPUS_NOTICES_DIR / str(item["filename"])).read_text(encoding="utf-8")
    extractor = (
        extractor_factory()
        if extractor_factory is not None
        else BedrockFactExtractor(model_id=model_id, max_retries=2)
    )
    res = _extract_with_backoff(extractor, notice_text)
    leaked = _independent_leak_check(res, notice_text)

    final_rules = sorted({v.rule for v in res.violations})
    init_rules = sorted({v.rule for v in res.initial_violations})
    sample_detail = res.violations[0].detail if res.violations else None
    entry_count = len(res.fact_table.iter_entries()) if res.fact_table is not None else 0
    retried = res.attempts > 1
    recovered = bool(retried and res.passed)

    return Tier1CaseResult(
        case_id=str(item["id"]),
        title=str(item["title"]),
        category=str(item["category"]),
        source=str(item["source"]),
        passed=res.passed and not leaked,
        attempts=res.attempts,
        retried=retried,
        recovered_by_retry=recovered,
        passed_with_leak=leaked,
        final_violation_rules=final_rules,
        initial_violation_rules=init_rules,
        sample_violation_detail=sample_detail,
        entry_count=entry_count,
        input_tokens=res.input_tokens,
        output_tokens=res.output_tokens,
        latency_ms=res.latency_ms,
        estimated_cost_usd=_estimate_cost_usd(res.input_tokens, res.output_tokens, model_id),
    )


def _render_tier1_markdown(summary: Tier1Summary, cases: list[Tier1CaseResult]) -> str:
    def pct(v: float) -> str:
        return f"{v * 100:.1f}%"

    mark = lambda ok: "PASS" if ok else "**FAIL**"
    lines = [
        f"# Tier 1 대규모 자동 검증 리포트 ({summary.split.upper()} · {summary.version})",
        "",
        f"- **모델**: `{summary.model_id}`",
        f"- **대상 건수**: {summary.total}편 (`passed={summary.passed_count}`, `blocked={summary.blocked_count}`)",
        f"- **SLO 종합 판정**: **{'PASS (목표 달성)' if summary.slo_passed else 'FAIL (목표 미달 — 개선 필요)'}**",
        "",
        "## 1. 사전 목표 합격선(SLO) 대비 실측 결과",
        "",
        "| SLO 항목 | 목표 기준 | 실측 결과 | 판정 |",
        "| --- | :---: | :---: | :---: |",
        f"| **출고(통과) 문서 가짜 숫자 유출률** | `0.0%` | **{pct(summary.passed_doc_leak_rate)}** | {mark(summary.slo_checks['passed_leak_zero'])} |",
        f"| **재시도 후 가짜 숫자 최종 차단율** | `≤ 2.0%` | **{pct(summary.final_hallucination_block_rate)}** | {mark(summary.slo_checks['halluc_block_within_2pct'])} |",
        f"| **전체 자동 출고율 (가드레일 통과율)** | `≥ 90.0%` | **{pct(summary.guardrail_pass_rate)}** | {mark(summary.slo_checks['guardrail_pass_ge_90pct'])} |",
        "",
        "## 2. 운영 지표 요약",
        "",
        f"- **1차 통과**: {summary.first_pass_count}편 / {summary.total}편",
        f"- **재시도 실행**: {summary.retried_count}편 (자동 복구 {summary.recovered_count}편, 복구율 **{pct(summary.retry_recovery_rate)}**)",
        f"- **지연 시간**: 평균 {summary.avg_latency_ms:.0f} ms / P95 {summary.p95_latency_ms:.0f} ms",
        f"- **총 추정 비용**: `${summary.total_cost_usd:.4f}`",
        "",
        "## 3. 차단 규칙별 분포",
        "",
        "| 위반 규칙 | 최종 차단 건수 |",
        "| --- | :---: |",
    ]
    if summary.rule_counts:
        for rule, cnt in sorted(summary.rule_counts.items(), key=lambda x: -x[1]):
            lines.append(f"| `{rule}` | {cnt} |")
    else:
        lines.append("| 없음 | 0 |")

    failed = [c for c in cases if not c.passed]
    lines.extend(["", "## 4. 대표 차단(FAIL) 사례 상세 (최대 15건)", ""])
    if not failed:
        lines.append("_차단된 사례 없음_")
    else:
        lines.append("| ID | 제목 | 시도 | 차단 규칙 | 대표 사유 |")
        lines.append("| --- | --- | :---: | --- | --- |")
        for c in failed[:15]:
            detail = (c.sample_violation_detail or "").replace("|", "/").replace("\n", " ")[:120]
            lines.append(
                f"| {c.case_id} | {c.title[:35]} | {c.attempts}회 | `{', '.join(c.final_violation_rules)}` | {detail} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_corpus_eval(
    *,
    split: str = "dev",
    limit: Optional[int] = None,
    only_new: bool = False,
    workers: int = 4,
    model_id: str = "apac.amazon.nova-pro-v1:0",
    version: str = "pilot_v1",
    reports_dir: Optional[Path] = None,
    extractor_factory: Optional[Callable[[], BedrockFactExtractor]] = None,
) -> tuple[Tier1Summary, list[Tier1CaseResult]]:
    manifest_path = CORPUS_DIR / f"{split}_manifest.json"
    items: list[dict[str, object]] = json.loads(manifest_path.read_text(encoding="utf-8"))
    if only_new:
        items = [it for it in items if it.get("source") == "bizinfo.go.kr"]
    if limit is not None:
        items = items[:limit]
    if not items:
        raise ValueError("No corpus items selected for evaluation")

    results: list[Tier1CaseResult] = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_evaluate_one, item, model_id, extractor_factory): item
            for item in items
        }
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 5 == 0 or done == len(items):
                status = "PASS" if res.passed else f"FAIL({','.join(res.final_violation_rules)})"
                print(f"[{done}/{len(items)}] {res.case_id} -> {status}", flush=True)

    results.sort(key=lambda r: r.case_id)
    total = len(results)
    passed_count = sum(1 for r in results if r.passed)
    blocked_count = total - passed_count
    first_pass_count = sum(1 for r in results if r.passed and r.attempts == 1)
    retried_count = sum(1 for r in results if r.retried)
    recovered_count = sum(1 for r in results if r.recovered_by_retry)

    passed_leak_count = sum(1 for r in results if r.passed_with_leak)
    passed_doc_leak_rate = (
        round(passed_leak_count / passed_count, 4) if passed_count else 0.0
    )
    halluc_block_count = sum(
        1 for r in results if (not r.passed) and ("unstated_number" in r.final_violation_rules)
    )
    final_halluc_block_rate = round(halluc_block_count / total, 4)
    guardrail_pass_rate = round(passed_count / total, 4)
    retry_recovery_rate = (
        round(recovered_count / retried_count, 4) if retried_count else 0.0
    )

    latencies = sorted(r.latency_ms for r in results)
    avg_latency_ms = round(sum(latencies) / total, 1)
    p95_idx = min(total - 1, int(total * 0.95))
    p95_latency_ms = float(latencies[p95_idx])
    total_cost_usd = round(sum(r.estimated_cost_usd for r in results), 4)

    rule_counter: Counter[str] = Counter()
    for r in results:
        for rule in r.final_violation_rules:
            rule_counter[rule] += 1

    slo_checks = {
        "passed_leak_zero": passed_doc_leak_rate <= SLO_TARGETS["max_passed_leak_rate"],
        "halluc_block_within_2pct": final_halluc_block_rate <= SLO_TARGETS["max_final_halluc_block_rate"],
        "guardrail_pass_ge_90pct": guardrail_pass_rate >= SLO_TARGETS["min_guardrail_pass_rate"],
    }

    summary = Tier1Summary(
        split=split,
        version=version,
        model_id=model_id,
        total=total,
        passed_count=passed_count,
        blocked_count=blocked_count,
        first_pass_count=first_pass_count,
        retried_count=retried_count,
        recovered_count=recovered_count,
        passed_doc_leak_rate=passed_doc_leak_rate,
        final_hallucination_block_rate=final_halluc_block_rate,
        guardrail_pass_rate=guardrail_pass_rate,
        retry_recovery_rate=retry_recovery_rate,
        avg_latency_ms=avg_latency_ms,
        p95_latency_ms=p95_latency_ms,
        total_cost_usd=total_cost_usd,
        slo_checks=slo_checks,
        slo_passed=all(slo_checks.values()),
        rule_counts=dict(rule_counter),
    )

    out_dir = reports_dir or REPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"tier1_{split}_{version}"
    (out_dir / f"{stem}.md").write_text(
        _render_tier1_markdown(summary, results), encoding="utf-8"
    )
    (out_dir / f"{stem}.json").write_text(
        json.dumps(
            {
                "summary": summary.model_dump(),
                "cases": [c.model_dump() for c in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary, results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run parallel Tier 1 evaluation")
    parser.add_argument("--split", choices=["dev", "holdout"], default="dev")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only-new", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", default="apac.amazon.nova-pro-v1:0")
    parser.add_argument("--version", default="pilot_v1")
    args = parser.parse_args()

    summary, _ = run_corpus_eval(
        split=args.split,
        limit=args.limit,
        only_new=args.only_new,
        workers=args.workers,
        model_id=args.model,
        version=args.version,
    )
    print(
        f"\n=== Tier 1 ({summary.split} · {summary.version}, n={summary.total}) ===\n"
        f"SLO PASS={summary.slo_passed} | "
        f"passed_leak={summary.passed_doc_leak_rate*100:.1f}% | "
        f"halluc_block={summary.final_hallucination_block_rate*100:.1f}% | "
        f"pass_rate={summary.guardrail_pass_rate*100:.1f}% | "
        f"cost=${summary.total_cost_usd:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
