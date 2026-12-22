"""Offline integrity and runner tests for Tier 2 Holdout Recall evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from src.bedrock_client import ExtractionResult
from src.evaluator import _compact
from src.guardrails import extract_number_values, quote_in_notice
from src.schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    FactChannel,
    FactEntry,
    PolicyFactTable,
    WhoSection,
)
from src.tier2_eval import (
    TIER2_GOLDEN_PATH,
    load_tier2_golden,
    run_tier2_eval,
)

BASE_DIR = Path(__file__).resolve().parents[1]
CORPUS_DIR = BASE_DIR / "data" / "corpus"
NOTICES_DIR = CORPUS_DIR / "notices"


def test_holdout_tier2_golden_integrity() -> None:
    cases = load_tier2_golden(TIER2_GOLDEN_PATH)
    assert len(cases) == 12

    holdout_ids = {
        item["id"]
        for item in json.loads((CORPUS_DIR / "holdout_manifest.json").read_text(encoding="utf-8"))
    }
    dev_ids = {
        item["id"]
        for item in json.loads((CORPUS_DIR / "dev_manifest.json").read_text(encoding="utf-8"))
    }

    seen_ids: set[str] = set()
    for case in cases:
        assert case.id in holdout_ids, f"{case.id} not in holdout_manifest"
        assert case.id not in dev_ids, f"{case.id} leaked from dev_manifest"
        assert case.id not in seen_ids, f"duplicate case id {case.id}"
        seen_ids.add(case.id)

        notice_path = NOTICES_DIR / case.notice_file
        assert notice_path.exists(), f"missing notice file {case.notice_file}"
        notice_text = notice_path.read_text(encoding="utf-8")

        assert quote_in_notice(case.sample_quote, notice_text), (
            f"{case.id} sample_quote not found in raw notice: {case.sample_quote}"
        )

        notice_nums = extract_number_values(notice_text)
        for num in case.required_numbers:
            assert num in notice_nums, (
                f"{case.id} required number {num} not in notice numbers {sorted(notice_nums)}"
            )

        compact_notice = _compact(notice_text)
        for kw in case.required_keywords:
            assert _compact(kw) in compact_notice, (
                f"{case.id} required keyword {kw!r} not in raw notice"
            )


class _MockExtractor:
    def extract_with_retry(self, notice_text: str) -> ExtractionResult:
        if "나주시" in notice_text:
            ft = PolicyFactTable(
                policy="나주시 2027년 농산물 중형 저온저장고 설치 지원사업",
                issuer="나주시",
                who=WhoSection(
                    headline="원예농산물 재배농가",
                    all=[
                        FactEntry(
                            text="2ha 이상 원예농산물 재배농가 및 농업법인",
                            quote="2ha 이상 원예농산물 재배농가ㆍ농업법인ㆍ생산자단체",
                        )
                    ],
                ),
                benefit=BenefitSection(
                    amount=FactAmount(
                        label="지원내용",
                        text="66㎡(20평) 이상 저온저장고 설치비 지원",
                        quote="66㎡(20평) 이상 철골조 저온저장고 설치비 지원",
                    )
                ),
                apply=ApplySection(
                    channels=[
                        FactChannel(
                            text="읍면동 행정복지센터 방문 접수",
                            quote="방문 접수",
                        )
                    ]
                ),
            )
        else:
            ft = PolicyFactTable(
                policy="2027년 조달청 우수제품 지정계획",
                issuer="조달청",
                who=WhoSection(
                    headline="조달청 지정 대상 기업",
                    all=[
                        FactEntry(
                            text="물품 및 소프트웨어 생산 기업",
                            quote="정한 기업이 생산하는 물품 및 소프트웨어로서",
                        )
                    ],
                ),
                benefit=BenefitSection(
                    amount=FactAmount(
                        label="지원내용",
                        text="조달청 우수제품 지정 지원",
                        quote="조달청 우수제품 지정 지원",
                    )
                ),
                apply=ApplySection(
                    channels=[
                        FactChannel(
                            text="온라인 접수 (조달청)",
                            quote="온라인 접수 (조달청)",
                        )
                    ]
                ),
            )
        return ExtractionResult(
            fact_table=ft,
            passed=True,
            attempts=1,
            input_tokens=1000,
            output_tokens=200,
            latency_ms=500,
            model_id="mock-nova-pro",
        )


def test_tier2_eval_offline_runner(tmp_path: Path) -> None:
    all_raw = json.loads(TIER2_GOLDEN_PATH.read_text(encoding="utf-8"))
    subset_path = tmp_path / "subset.json"
    subset_path.write_text(json.dumps(all_raw[:2], ensure_ascii=False), encoding="utf-8")
    reports_dir = tmp_path / "reports"

    report = run_tier2_eval(
        workers=2,
        version="test",
        model_id="mock-nova-pro",
        golden_path=subset_path,
        notices_dir=NOTICES_DIR,
        reports_dir=reports_dir,
        extractor_factory=lambda: _MockExtractor(),  # type: ignore[return-value]
    )

    assert report.summary.case_count == 2
    assert report.summary.zero_hallucination_doc_rate == 1.0
    assert report.summary.avg_required_number_recall == 1.0
    assert report.summary.avg_required_keyword_recall == 1.0
    assert report.summary.guardrail_pass_rate == 1.0
    assert (reports_dir / "tier2_holdout_recall_test.json").exists()
    assert (reports_dir / "tier2_holdout_recall_test.md").exists()
