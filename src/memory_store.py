"""Lightweight SQLite long-term memory store for HITL feedback Closed-Loop (v3)."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
SCHEMA_PATH = SQL_DIR / "schema.sql"

RuleType = Literal["parenthetical_caveat", "required_clause", "forbidden_pattern"]


class MemoryRule(BaseModel):
    memory_id: int
    namespace: str = "hitl_feedback"
    domain: Optional[str] = None
    target: Optional[str] = None
    region: Optional[str] = None
    rule_type: RuleType
    pattern: str
    guidance: str
    source_policy_id: Optional[str] = None
    hit_count: int = 1
    created_at: str


class PolicyMemoryStore:
    """LangGraph Store-compatible SQLite long-term memory for HITL feedback rules."""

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

    def save_feedback(
        self,
        *,
        rule_type: RuleType,
        pattern: str,
        guidance: str,
        domain: Optional[str] = None,
        target: Optional[str] = None,
        region: Optional[str] = None,
        source_policy_id: Optional[str] = None,
        namespace: str = "hitl_feedback",
    ) -> MemoryRule:
        """Persist or deduplicate-increment a HITL feedback rule."""
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = conn.execute(
                """
                SELECT * FROM agent_memories
                WHERE namespace = ?
                  AND domain IS ?
                  AND target IS ?
                  AND region IS ?
                  AND rule_type = ?
                  AND pattern = ?
                """,
                (namespace, domain, target, region, rule_type, pattern),
            ).fetchone()

            if existing is not None:
                new_hits = int(existing["hit_count"]) + 1
                conn.execute(
                    """
                    UPDATE agent_memories
                    SET hit_count = ?, guidance = ?, source_policy_id = COALESCE(?, source_policy_id)
                    WHERE memory_id = ?
                    """,
                    (new_hits, guidance, source_policy_id, existing["memory_id"]),
                )
                row = conn.execute(
                    "SELECT * FROM agent_memories WHERE memory_id = ?",
                    (existing["memory_id"],),
                ).fetchone()
            else:
                cur = conn.execute(
                    """
                    INSERT INTO agent_memories (
                        namespace, domain, target, region, rule_type, pattern,
                        guidance, source_policy_id, hit_count, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        namespace,
                        domain,
                        target,
                        region,
                        rule_type,
                        pattern,
                        guidance,
                        source_policy_id,
                        now,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM agent_memories WHERE memory_id = ?",
                    (cur.lastrowid,),
                ).fetchone()

        return MemoryRule.model_validate(dict(row))

    def recall_rules(
        self,
        *,
        domains: Optional[list[str]] = None,
        targets: Optional[list[str]] = None,
        regions: Optional[list[str]] = None,
        namespace: str = "hitl_feedback",
        limit: int = 10,
    ) -> list[MemoryRule]:
        """Recall rules matching any of the candidate domains, targets, or regions."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_memories
                WHERE namespace = ?
                ORDER BY hit_count DESC, memory_id DESC
                """,
                (namespace,),
            ).fetchall()

        domain_set = set(domains or [])
        target_set = set(targets or [])
        region_set = set(regions or [])

        matched: list[MemoryRule] = []
        for r in rows:
            if r["domain"] is not None and (not domain_set or r["domain"] not in domain_set):
                continue
            if r["target"] is not None and (not target_set or r["target"] not in target_set):
                continue
            if r["region"] is not None and (not region_set or r["region"] not in region_set):
                continue
            matched.append(MemoryRule.model_validate(dict(r)))
            if len(matched) >= limit:
                break
        return matched

    def seed_default_hitl_memories(self) -> list[MemoryRule]:
        """Idempotently seed real HITL lessons from the 111-notice evaluation."""
        defaults = [
            {
                "domain": "금융·자금",
                "target": "청년",
                "region": None,
                "rule_type": "parenthetical_caveat",
                "pattern": "주민등록 포함",
                "guidance": "거주 요건 요약 시 괄호 안 법적 단서(주민등록 포함)를 생략하지 말고 원문 그대로 표기",
                "source_policy_id": "PBLN_000000000128258",
            },
            {
                "domain": "복지·체육",
                "target": None,
                "region": None,
                "rule_type": "required_clause",
                "pattern": "자부담",
                "guidance": "바우처·이용권 지원 시 원문에 자부담 조건이 있으면 카드뉴스에 명시",
                "source_policy_id": "DEV_01",
            },
        ]
        seeded: list[MemoryRule] = []
        with self._connect() as conn:
            for item in defaults:
                existing = conn.execute(
                    """
                    SELECT * FROM agent_memories
                    WHERE namespace = 'hitl_feedback'
                      AND domain IS ?
                      AND target IS ?
                      AND region IS ?
                      AND rule_type = ?
                      AND pattern = ?
                    """,
                    (
                        item["domain"],
                        item["target"],
                        item["region"],
                        item["rule_type"],
                        item["pattern"],
                    ),
                ).fetchone()
                if existing is not None:
                    seeded.append(MemoryRule.model_validate(dict(existing)))
                else:
                    seeded.append(self.save_feedback(**item))  # type: ignore[arg-type]
        return seeded

    def analyze_implicit_feedback(
        self,
        *,
        original_script: str,
        approved_script: str,
        original_screen: str = "",
        approved_screen: str = "",
        rejected_scripts: Optional[list[str]] = None,
        policy_ids: Optional[list[str]] = None,
        domain: Optional[str] = None,
        region: Optional[str] = None,
        stage: str = "step2_script",
        selection_diff: Optional[str] = None,
    ) -> list[MemoryRule]:
        """Automatically infer HITL memory rules from user edits/selections across AI-assisted stages."""
        source_pid = policy_ids[0] if policy_ids else None
        if stage != "step2_script":
            diff_text = (selection_diff or "").strip()
            if not diff_text and approved_script.strip() != original_script.strip():
                diff_text = f"{original_script[:40]} -> {approved_script[:40]}"
            if not diff_text:
                return []
            rule = self.save_feedback(
                rule_type="required_clause",
                pattern=f"[{stage}] {diff_text[:90]}",
                guidance=f"{stage} 단계 AI 추천 대비 사용자 선택/수정 반영: {diff_text[:180]}",
                domain=domain,
                region=region,
                source_policy_id=source_pid,
            )
            return [rule]

        orig_combined = f"{original_script}\n{original_screen}".strip()
        appr_combined = f"{approved_script}\n{approved_screen}".strip()
        rejected_pool = "\n".join(rejected_scripts or [])
        baseline = f"{orig_combined}\n{rejected_pool}".strip()

        if not appr_combined or (
            re.sub(r"\s+", "", orig_combined) == re.sub(r"\s+", "", appr_combined)
            and not rejected_scripts
        ):
            return []

        saved: list[MemoryRule] = []
        seen_patterns: set[tuple[str, str]] = set()

        def _add(rule_type: RuleType, pattern: str, guidance: str) -> None:
            key = (rule_type, pattern)
            if not pattern or key in seen_patterns:
                return
            seen_patterns.add(key)
            saved.append(
                self.save_feedback(
                    rule_type=rule_type,
                    pattern=pattern[:120],
                    guidance=guidance[:240],
                    domain=domain,
                    region=region,
                    source_policy_id=source_pid,
                )
            )

        # 1. Parenthetical caveats added by user in approved version
        orig_parens = {m.strip() for m in re.findall(r"\(([^()]{2,50})\)", baseline)}
        for m in re.findall(r"\(([^()]{2,50})\)", appr_combined):
            inner = m.strip()
            if inner and inner not in orig_parens:
                _add(
                    "parenthetical_caveat",
                    inner,
                    f"사용자 수정 반영: 괄호 단서 '({inner})'을(를) 생략하지 말고 유지",
                )

        # 2. Required policy condition keywords added by user
        for kw in ("자부담", "중복", "주민등록", "소득", "매출", "마감", "한도", "제외", "예산 소진"):
            if kw in appr_combined and kw not in orig_combined:
                _add(
                    "required_clause",
                    kw,
                    f"사용자 보완 반영: '{kw}' 관련 조건·단서를 대본과 화면에 누락 없이 명시",
                )

        # 3. Overclaims or unstated payment words removed by user
        for bad in ("누구나", "무조건", "조건 없이", "전 국민", "현금", "현물", "선착순"):
            if bad in baseline and bad not in appr_combined:
                _add(
                    "forbidden_pattern",
                    bad,
                    f"사용자 삭제 반영: 근거 없는 '{bad}' 표현 사용 금지",
                )

        # 4. Fallback summary when user edited/rejected drafts without hitting specific keywords
        if not saved and (
            re.sub(r"\s+", "", orig_combined) != re.sub(r"\s+", "", appr_combined)
            or bool(rejected_scripts)
        ):
            diff_lines = [
                ln.strip()
                for ln in appr_combined.splitlines()
                if ln.strip() and ln.strip() not in orig_combined
            ]
            snippet = (diff_lines[0] if diff_lines else approved_script.strip())[:60]
            if snippet:
                _add(
                    "required_clause",
                    snippet,
                    "사용자 최종 승인본 vs 이전/반려 대본 비교에서 도출된 선호 표현 유지",
                )

        return saved
