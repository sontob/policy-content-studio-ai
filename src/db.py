"""SQLite operational telemetry store and analytics query runner."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel

from .evaluator import CaseScore, GoldenCase, ModeSummary
from .guardrails import Violation

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
SCHEMA_PATH = SQL_DIR / "schema.sql"


class SpanRecord(BaseModel):
    case_id: str
    stage: str
    status: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    model_id: Optional[str] = None
    escalated: bool = False


class GuardrailEventRecord(BaseModel):
    case_id: str
    attempt: int
    violation: Violation


class FactEntryRecord(BaseModel):
    case_id: str
    section_path: str
    text: str
    note: Optional[str] = None
    limits: bool = False
    quote: str
    matched_chunk_id: Optional[str] = None
    evidence_score: Optional[float] = None


class HumanFeedbackRecord(BaseModel):
    case_id: str
    section_path: str
    before_text: str
    after_text: str
    reason: str
    reviewer: str = "analyst"


class EvalDatabase:
    """Persist eval runs, spans, guardrail events, and grounded facts in SQLite."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(ddl)
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(run_spans)").fetchall()
            }
            if "model_id" not in cols:
                conn.execute("ALTER TABLE run_spans ADD COLUMN model_id TEXT")
            if "escalated" not in cols:
                conn.execute(
                    "ALTER TABLE run_spans ADD COLUMN escalated INTEGER NOT NULL DEFAULT 0"
                )

    def delete_run(self, run_id: str) -> None:
        with self._connect() as conn:
            for tbl in (
                "human_feedback",
                "fact_entries",
                "guardrail_events",
                "run_spans",
                "run_cases",
                "eval_runs",
            ):
                conn.execute(f"DELETE FROM {tbl} WHERE run_id = ?", (run_id,))

    def clear_all(self) -> None:
        with self._connect() as conn:
            for tbl in (
                "human_feedback",
                "fact_entries",
                "guardrail_events",
                "run_spans",
                "run_cases",
                "eval_runs",
            ):
                conn.execute(f"DELETE FROM {tbl}")

    def save_run(
        self,
        run_id: str,
        summary: ModeSummary,
        cases_by_id: dict[str, GoldenCase],
        scores: list[CaseScore],
        spans: list[SpanRecord],
        events: list[GuardrailEventRecord],
        entries: list[FactEntryRecord],
        *,
        model_id: str = "mock-claude",
        prompt_version: str = "v1.0",
        feedbacks: Optional[list[HumanFeedbackRecord]] = None,
    ) -> None:
        started_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO eval_runs (
                    run_id, mode, model_id, prompt_version, started_at, case_count,
                    zero_hallucination_doc_rate, guardrail_pass_rate,
                    avg_latency_ms, total_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    summary.mode,
                    model_id,
                    prompt_version,
                    started_at,
                    summary.case_count,
                    summary.zero_hallucination_doc_rate,
                    summary.guardrail_pass_rate,
                    summary.avg_latency_ms,
                    summary.total_cost_usd,
                ),
            )
            conn.executemany(
                """
                INSERT INTO run_cases (
                    run_id, case_id, policy_name, category, attempts,
                    guardrail_passed, zero_hallucination, recovered_by_retry,
                    required_number_recall, required_keyword_recall,
                    latency_ms, estimated_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        s.case_id,
                        s.policy_name,
                        cases_by_id[s.case_id].category,
                        s.attempts,
                        int(s.guardrail_passed),
                        int(s.zero_hallucination),
                        int(s.recovered_by_retry),
                        s.required_number_recall,
                        s.required_keyword_recall,
                        s.latency_ms,
                        s.estimated_cost_usd,
                    )
                    for s in scores
                ],
            )
            conn.executemany(
                """
                INSERT INTO run_spans (
                    run_id, case_id, stage, status, latency_ms,
                    input_tokens, output_tokens, cost_usd, model_id, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        sp.case_id,
                        sp.stage,
                        sp.status,
                        sp.latency_ms,
                        sp.input_tokens,
                        sp.output_tokens,
                        sp.cost_usd,
                        sp.model_id or model_id,
                        int(sp.escalated),
                    )
                    for sp in spans
                ],
            )
            conn.executemany(
                """
                INSERT INTO guardrail_events (
                    run_id, case_id, attempt, field_path, rule, detail, severity
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        ev.case_id,
                        ev.attempt,
                        ev.violation.path,
                        ev.violation.rule,
                        ev.violation.detail,
                        ev.violation.severity,
                    )
                    for ev in events
                ],
            )
            conn.executemany(
                """
                INSERT INTO fact_entries (
                    run_id, case_id, section_path, text, note, limits,
                    quote, matched_chunk_id, evidence_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        en.case_id,
                        en.section_path,
                        en.text,
                        en.note,
                        int(en.limits),
                        en.quote,
                        en.matched_chunk_id,
                        en.evidence_score,
                    )
                    for en in entries
                ],
            )
            if feedbacks:
                conn.executemany(
                    """
                    INSERT INTO human_feedback (
                        run_id, case_id, section_path, before_text,
                        after_text, reason, reviewer, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            run_id,
                            fb.case_id,
                            fb.section_path,
                            fb.before_text,
                            fb.after_text,
                            fb.reason,
                            fb.reviewer,
                            started_at,
                        )
                        for fb in feedbacks
                    ],
                )

    def insert_spans(
        self,
        run_id: str,
        spans: list[SpanRecord],
        *,
        mode: str = "live",
        model_id: str = "unknown",
        prompt_version: str = "v3.0",
    ) -> None:
        """Persist standalone execution spans (ensuring parent eval_runs row exists)."""
        if not spans:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO eval_runs (
                    run_id, mode, model_id, prompt_version, started_at, case_count,
                    zero_hallucination_doc_rate, guardrail_pass_rate,
                    avg_latency_ms, total_cost_usd
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, mode, model_id, prompt_version, now_iso, 1, 1.0, 1.0, 0.0, 0.0),
            )
            conn.executemany(
                """
                INSERT INTO run_spans (
                    run_id, case_id, stage, status, latency_ms,
                    input_tokens, output_tokens, cost_usd, model_id, escalated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        run_id,
                        sp.case_id,
                        sp.stage,
                        sp.status,
                        sp.latency_ms,
                        sp.input_tokens,
                        sp.output_tokens,
                        sp.cost_usd,
                        sp.model_id or model_id,
                        int(sp.escalated),
                    )
                    for sp in spans
                ],
            )

    def enqueue_hitl_review(
        self,
        policy_id: str,
        reasons: list[str],
        *,
        request_text: Optional[str] = None,
        number_density: Optional[float] = None,
        missing_caveats: Optional[list[str]] = None,
    ) -> int:
        """Insert an omission-control HITL review item and return queue_id."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hitl_review_queue (
                    policy_id, request_text, reasons_json, number_density,
                    missing_caveats_json, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    policy_id,
                    request_text,
                    json.dumps(reasons, ensure_ascii=False),
                    number_density,
                    json.dumps(missing_caveats or [], ensure_ascii=False),
                    now_iso,
                ),
            )
            return int(cur.lastrowid or 0)

    def list_hitl_queue(self, status: Optional[str] = "pending") -> list[dict[str, Any]]:
        """List HITL review queue items."""
        sql = "SELECT * FROM hitl_review_queue"
        params: tuple[Any, ...] = ()
        if status is not None:
            sql += " WHERE status = ?"
            params = (status,)
        sql += " ORDER BY queue_id DESC"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["reasons"] = json.loads(item.pop("reasons_json", "[]"))
            item["missing_caveats"] = json.loads(item.pop("missing_caveats_json", "[]"))
            out.append(item)
        return out

    def _query(self, sql: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def query_mode_comparison(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                mode,
                model_id,
                prompt_version,
                run_id,
                case_count,
                ROUND(zero_hallucination_doc_rate * 100, 1) AS zero_hallucination_pct,
                ROUND(guardrail_pass_rate * 100, 1) AS guardrail_pass_pct,
                ROUND(avg_latency_ms, 1) AS avg_latency_ms,
                ROUND(total_cost_usd, 4) AS total_cost_usd
            FROM eval_runs
            ORDER BY started_at DESC, mode
            """
        )

    def query_violations_by_category(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                rc.category,
                ge.rule,
                COUNT(*) AS event_count
            FROM guardrail_events ge
            JOIN run_cases rc
              ON rc.run_id = ge.run_id
             AND rc.case_id = ge.case_id
            GROUP BY rc.category, ge.rule
            ORDER BY event_count DESC, rc.category
            """
        )

    def query_stage_latency(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                stage,
                COUNT(*) AS span_count,
                ROUND(AVG(latency_ms), 1) AS avg_latency_ms,
                MAX(latency_ms) AS max_latency_ms,
                SUM(input_tokens) AS total_input_tokens,
                SUM(output_tokens) AS total_output_tokens,
                ROUND(SUM(cost_usd), 4) AS total_cost_usd
            FROM run_spans
            GROUP BY stage
            ORDER BY avg_latency_ms DESC
            """
        )

    def query_recovered_cases(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                rc.case_id,
                rc.policy_name,
                rc.category,
                rc.attempts,
                GROUP_CONCAT(ge.rule, ', ') AS initial_rules
            FROM run_cases rc
            JOIN guardrail_events ge
              ON ge.run_id = rc.run_id
             AND ge.case_id = rc.case_id
            WHERE rc.recovered_by_retry = 1
            GROUP BY rc.run_id, rc.case_id, rc.policy_name, rc.category, rc.attempts
            ORDER BY rc.case_id
            """
        )

    def query_low_evidence_entries(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                case_id,
                section_path,
                text,
                matched_chunk_id,
                ROUND(evidence_score, 3) AS evidence_score
            FROM fact_entries
            WHERE evidence_score IS NULL OR evidence_score < 0.70
            ORDER BY evidence_score ASC, case_id
            """
        )

    def query_human_feedback_summary(self) -> list[dict[str, Any]]:
        return self._query(
            """
            SELECT
                rc.category,
                hf.section_path,
                hf.reason,
                COUNT(*) AS feedback_count
            FROM human_feedback hf
            JOIN run_cases rc
              ON rc.run_id = hf.run_id
             AND rc.case_id = hf.case_id
            GROUP BY rc.category, hf.section_path, hf.reason
            ORDER BY feedback_count DESC, rc.category
            """
        )

    def render_sql_analytics_markdown(self) -> str:
        sections: list[str] = [
            "# SQL 운영 분석 · 모니터링 리포트",
            "",
            "- **저장소**: SQLite (`cloud-eval/data/eval.db` — PostgreSQL/AWS RDS 호환 스키마)",
            "- **쿼리 출처**: `cloud-eval/sql/analytics.sql`",
            "",
        ]

        def add_table(title: str, rows: list[dict[str, Any]]) -> None:
            sections.append(f"## {title}")
            sections.append("")
            if not rows:
                sections.append("_조회 결과 없음 (모두 정상 기준 충족)_")
                sections.append("")
                return
            cols = list(rows[0].keys())
            sections.append("| " + " | ".join(cols) + " |")
            sections.append("| " + " | ".join("---" for _ in cols) + " |")
            for row in rows:
                sections.append(
                    "| " + " | ".join(str(row[c]) if row[c] is not None else "-" for c in cols) + " |"
                )
            sections.append("")

        add_table("Q1. 모드별 무결점 통과율 · 가드레일 통과율 · 비용 비교", self.query_mode_comparison())
        add_table("Q2. 공고 카테고리 × 위반 규칙별 가드레일 차단 건수 (JOIN)", self.query_violations_by_category())
        add_table("Q3. 파이프라인 단계(Span)별 평균 지연 시간 · 토큰 · 비용", self.query_stage_latency())
        add_table("Q4. 1차 차단 후 재시도(Retry)로 자동 복구된 케이스", self.query_recovered_cases())
        add_table("Q5. 원문 근거 매칭 점수 저조 항목 (evidence_score < 0.70)", self.query_low_evidence_entries())
        add_table("Q6. 사람 검수 피드백 집계 (Data Flywheel)", self.query_human_feedback_summary())
        return "\n".join(sections)
