"""Tests for clause chunking, evidence retrieval, and SQL operational analytics."""

from __future__ import annotations

from pathlib import Path

from src.db import EvalDatabase
from src.retriever import chunk_notice, retrieve_evidence
from src.runner import NOTICES_DIR, run_mock_eval


def test_chunk_notice_and_retrieve_evidence_on_real_notice() -> None:
    seoul_notice = (NOTICES_DIR / "09_서울특별시_공고_제2026-1440호.txt").read_text(
        encoding="utf-8"
    )
    chunks = chunk_notice(seoul_notice)
    assert len(chunks) >= 5

    matches = retrieve_evidence(
        "지원금액 : 월 최대 20만원(최대 12개월/240만원) ※ 생애 1회",
        chunks,
        top_k=2,
    )
    assert matches
    assert matches[0].score >= 0.6
    assert "20만원" in matches[0].snippet or "240만원" in matches[0].snippet


def test_db_persists_runs_spans_events_and_analytics_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "analytics_test.db"
    run_mock_eval(db_path=db_file)
    assert db_file.is_file()

    db = EvalDatabase(db_file)

    modes = db.query_mode_comparison()
    assert len(modes) == 2
    by_mode = {row["mode"]: row for row in modes}
    assert by_mode["guarded"]["model_id"] == "bedrock-claude-sonnet-4"
    assert by_mode["guarded"]["prompt_version"] == "fact-table-v2"
    assert by_mode["guarded"]["zero_hallucination_pct"] == 100.0
    assert by_mode["guarded"]["guardrail_pass_pct"] == 100.0
    assert by_mode["baseline"]["zero_hallucination_pct"] < 100.0

    violations = db.query_violations_by_category()
    assert len(violations) >= 3

    stages = db.query_stage_latency()
    stage_names = {row["stage"] for row in stages}
    assert {"parse", "extract_fact_table", "guardrail", "retrieve_evidence"} <= stage_names

    recovered = db.query_recovered_cases()
    assert len(recovered) == 3

    low_ev = db.query_low_evidence_entries()
    assert low_ev == []

    feedbacks = db.query_human_feedback_summary()
    assert len(feedbacks) == 2
    assert sum(row["feedback_count"] for row in feedbacks) == 2
