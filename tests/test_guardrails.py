"""Unit tests for Pydantic schema and deterministic fail-closed guardrails."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.guardrails import (
    evaluate_hitl_routing,
    extract_number_values,
    quote_in_notice,
    validate_fact_table,
)
from src.schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    FactEntry,
    FactExclusion,
    FactTier,
    PolicyFactTable,
    WhoSection,
)

NOTICES_DIR = Path(__file__).resolve().parents[1] / "data" / "notices"


def _load_kpass_notice() -> str:
    return (NOTICES_DIR / "10_kpass-notice.txt").read_text(encoding="utf-8")


def _valid_kpass_table() -> PolicyFactTable:
    return PolicyFactTable(
        policy="2026년 K-패스 대중교통비 환급 지원사업",
        issuer="국토교통부",
        who=WhoSection(
            headline="월 15회 이상 대중교통 이용 국민",
            all=[
                FactEntry(
                    text="월 15회 이상 대중교통 이용",
                    quote="월 15회 이상 대중교통(시내·마을버스, 지하철, 광역버스, GTX 등)을 이용하는 국민",
                    scope="key",
                ),
            ],
        ),
        benefit=BenefitSection(
            headline="대중교통비 일정 비율 환급",
            tiers=[
                FactTier(
                    who="청년",
                    text="만 19~34세 30% 환급",
                    quote="청년: 만 19세 이상 34세 이하",
                ),
                FactTier(
                    who="저소득층",
                    text="53.3% 환급",
                    quote="일반 20%, 청년 30%, 저소득층 53.3% 환급",
                ),
            ],
        ),
        exclusions=[
            FactExclusion(
                text="월 60회 초과 이용분 제외",
                quote="월 최대 60회까지 환급, 월 60회 초과 이용분은 환급 제외",
            ),
        ],
        apply=ApplySection(),
    )


def test_valid_fact_table_passes() -> None:
    notice = _load_kpass_notice()
    report = validate_fact_table(_valid_kpass_table(), notice)
    assert report.passed is True
    assert report.blocked_count == 0
    assert report.total_entries == 4


def test_korean_unit_and_arabic_numeral_equivalence() -> None:
    synthetic_notice = "고양시 학생 1인당 최대 400,000원 교복 구입비를 지원합니다."
    table = PolicyFactTable(
        policy="교복 구입비 지원",
        who=WhoSection(headline="고양시 학생"),
        benefit=BenefitSection(
            amount=FactAmount(
                label="교복비",
                text="1인당 최대 40만 원",
                quote="고양시 학생 1인당 최대 400,000원 교복 구입비를 지원합니다.",
            )
        ),
    )
    assert 400_000.0 in extract_number_values("최대 40만 원")
    report = validate_fact_table(table, synthetic_notice)
    assert report.passed is True


def test_unstated_number_hallucination_blocked() -> None:
    notice = _load_kpass_notice()
    table = _valid_kpass_table()
    table.benefit.amount = FactAmount(
        label="추가 지원금",
        text="연 최대 50만 원 추가 지원",
        quote="일반 20%, 청년 30%, 저소득층 53.3% 환급",
    )
    report = validate_fact_table(table, notice)
    assert report.passed is False
    assert any(v.rule == "unstated_number" for v in report.violations)


def test_unstated_payment_form_blocked() -> None:
    notice = _load_kpass_notice()
    table = _valid_kpass_table()
    table.who.all[0].note = "현금 지급"
    report = validate_fact_table(table, notice)
    assert report.passed is False
    assert any(v.rule == "unstated_payment_form" for v in report.violations)


def test_missing_quote_blocked() -> None:
    notice = _load_kpass_notice()
    table = _valid_kpass_table()
    table.who.all[0].quote = "공고문에 전혀 없는 가짜 근거 문장입니다"
    report = validate_fact_table(table, notice)
    assert report.passed is False
    assert any(v.rule == "missing_quote" for v in report.violations)


def test_overclaim_in_script_blocked() -> None:
    notice = _load_kpass_notice()
    report = validate_fact_table(
        _valid_kpass_table(),
        notice,
        draft_script="누구나 조건 없이 신청하면 교통비 30%를 돌려받습니다.",
    )
    assert report.passed is False
    assert any(v.rule == "overclaim" for v in report.violations)


def test_pydantic_schema_rejects_missing_required_fields() -> None:
    with pytest.raises(ValidationError):
        FactEntry(text="만 19~34세")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        PolicyFactTable(who=WhoSection(headline="청년"))  # type: ignore[call-arg]


def test_multiline_quote_grounding_and_fabrication_blocked() -> None:
    notice = _load_kpass_notice()
    multiline_valid = "K-패스 누리집 또는 앱에서 회원가입 후 K-패스 전용 카드를 발급받아 등록\n카드사 누리집·앱에서 K-패스 전용 카드 신청"
    assert quote_in_notice(multiline_valid, notice) is True

    multiline_fabricated = "K-패스 누리집 또는 앱에서 회원가입 후 K-패스 전용 카드를 발급받아 등록\n공고문에 없는 가짜 문장"
    assert quote_in_notice(multiline_fabricated, notice) is False


def test_hitl_routing_triggers_on_low_number_density() -> None:
    notice = (
        "지원 대상: 만 19세 이상 34세 이하 청년, 월 소득 250만원 이하, "
        "임차보증금 5,000만원 이하, 월세 최대 20만원 12개월 지원 (총 240만원)"
    )
    sparse_extract = "만 19세 이상 청년에게 월세 최대 20만원을 지원합니다."
    res = evaluate_hitl_routing(sparse_extract, notice, min_number_density=0.5)

    assert res.needs_hitl_review is True
    assert res.number_density < 0.5
    assert any("밀도" in r for r in res.reasons)


def test_hitl_routing_triggers_on_missing_parenthetical_caveat() -> None:
    notice = (
        "서울시 거주(주민등록 포함) 청년에게 최대 20만원을 지원하며 "
        "자부담 10% 필수입니다. (중복지원 불가)"
    )
    extracted = "서울시 거주 청년에게 최대 20만원을 지원하며 자부담 10% 필수입니다."
    res = evaluate_hitl_routing(extracted, notice, min_number_density=0.5)

    assert res.needs_hitl_review is True
    assert "(주민등록 포함)" in res.missing_caveats
    assert "(중복지원 불가)" in res.missing_caveats
    assert any("괄호 단서" in r for r in res.reasons)
