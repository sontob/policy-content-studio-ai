"""Tests for golden_set.json integrity, evaluator scoring, and mock A/B runner."""

from __future__ import annotations

from pathlib import Path

from src.evaluator import PipelineOutput, evaluate_case
from src.guardrails import extract_number_values, quote_in_notice
from src.runner import NOTICES_DIR, REPORTS_DIR, load_golden_cases, run_mock_eval
from src.schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    PolicyFactTable,
    WhoSection,
)


def test_golden_set_ground_truth_matches_real_notices() -> None:
    cases = load_golden_cases()
    assert len(cases) == 11
    for case in cases:
        notice_path = NOTICES_DIR / case.notice_file
        assert notice_path.is_file(), f"Missing notice file: {notice_path}"
        notice_text = notice_path.read_text(encoding="utf-8")
        notice_numbers = extract_number_values(notice_text)
        for num in case.required_numbers:
            assert num in notice_numbers, (
                f"[{case.id}] required number {num} not found in {case.notice_file}"
            )
        assert quote_in_notice(case.sample_quote, notice_text), (
            f"[{case.id}] sample_quote not found in {case.notice_file}"
        )


def test_evaluate_case_metrics_accuracy() -> None:
    cases = load_golden_cases()
    kpass = next(c for c in cases if c.id == "10")
    notice_text = (NOTICES_DIR / kpass.notice_file).read_text(encoding="utf-8")

    good_table = PolicyFactTable(
        policy=kpass.policy_name,
        who=WhoSection(headline="월 15회 이상 대중교통 이용 국민"),
        benefit=BenefitSection(
            amount=FactAmount(
                label="환급률",
                text="일반 20%, 청년 30%, 저소득층 53.3%, 월 최대 60회, 환급 제외",
                quote=kpass.sample_quote,
            )
        ),
        apply=ApplySection(),
    )
    good_out = PipelineOutput(
        mode="guarded",
        case_id=kpass.id,
        fact_table=good_table,
        summary_text="월 15회 이상 대중교통 이용, 일반 20%, 청년 30%, 저소득층 53.3%, 월 최대 60회, 환급 제외",
    )
    good_score = evaluate_case(kpass, notice_text, good_out)
    assert good_score.numeric_hallucination_rate == 0.0
    assert good_score.required_number_recall == 1.0
    assert good_score.required_keyword_recall == 1.0
    assert good_score.guardrail_passed is True

    bad_out = PipelineOutput(
        mode="baseline",
        case_id=kpass.id,
        fact_table=None,
        summary_text="누구나 조건 없이 999,000원 현금 지급",
    )
    bad_score = evaluate_case(kpass, notice_text, bad_out)
    assert bad_score.numeric_hallucination_rate > 0.0
    assert bad_score.required_number_recall == 0.0
    assert bad_score.guardrail_passed is False
    assert set(bad_score.violation_rules) >= {
        "unstated_number",
        "unstated_payment_form",
        "overclaim",
    }


def test_mock_ab_runner_improves_all_key_metrics(tmp_path: Path) -> None:
    b_sum, g_sum, _, _ = run_mock_eval(db_path=tmp_path / "eval_test.db")
    assert b_sum.case_count == 11
    assert g_sum.case_count == 11
    assert g_sum.zero_hallucination_doc_rate == 1.0
    assert g_sum.strict_quote_doc_rate == 1.0
    assert b_sum.zero_hallucination_doc_rate < g_sum.zero_hallucination_doc_rate
    assert g_sum.avg_numeric_hallucination_rate == 0.0
    assert b_sum.avg_numeric_hallucination_rate > g_sum.avg_numeric_hallucination_rate
    assert g_sum.avg_required_number_recall > b_sum.avg_required_number_recall
    assert g_sum.guardrail_pass_rate == 1.0
    assert b_sum.guardrail_pass_rate < g_sum.guardrail_pass_rate
    assert g_sum.retry_recovery_rate == 1.0
    assert (REPORTS_DIR / "eval_report.md").is_file()
    assert (REPORTS_DIR / "sql_analytics.md").is_file()
    assert (REPORTS_DIR / "eval_report.json").is_file()


def test_guarded_empty_fact_table_fails_closed() -> None:
    cases = load_golden_cases()
    kpass = next(c for c in cases if c.id == "10")
    notice_text = (NOTICES_DIR / kpass.notice_file).read_text(encoding="utf-8")
    empty_out = PipelineOutput(
        mode="guarded",
        case_id=kpass.id,
        fact_table=None,
        summary_text="",
        attempts=3,
    )
    score = evaluate_case(kpass, notice_text, empty_out)
    assert score.guardrail_passed is False
    assert score.zero_hallucination is False
    assert "schema_error" in score.violation_rules
