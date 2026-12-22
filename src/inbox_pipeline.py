"""Autonomous background pipeline: multi-source sync -> KG/RAG -> LangGraph -> HITL Inbox."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from .connectors import CollectedNotice, PolicySourceConnector, default_connectors
from .curation_agent import PolicyCurationAgent
from .kg_store import PolicyKnowledgeGraph
from .memory_store import PolicyMemoryStore, RuleType
from .vector_rag import HybridPolicyRAG

SOURCE_LABEL_MAP = {
    "gg_gnews": "경기도",
    "goyang_bbs": "고양시",
    "bizinfo": "기업마당",
    "bizinfo.go.kr": "기업마당",
    "existing_11": "지자체·표본",
}


class AutonomousPolicyPipeline:
    """Runs collection, KG/RAG indexing, LangGraph curation & guardrails automatically; exposes HITL Inbox."""

    def __init__(
        self,
        db_path: Path,
        notices_dir: Path,
        *,
        kg: Optional[PolicyKnowledgeGraph] = None,
        rag: Optional[HybridPolicyRAG] = None,
        memory_store: Optional[PolicyMemoryStore] = None,
        agent: Optional[PolicyCurationAgent] = None,
        connectors: Optional[list[PolicySourceConnector]] = None,
    ) -> None:
        self.db_path = db_path
        self.notices_dir = notices_dir
        self.manifest_path = notices_dir.parent / "all_manifest.json"
        self.kg = kg or PolicyKnowledgeGraph(db_path)
        self.rag = rag or HybridPolicyRAG(db_path)
        self.memory_store = memory_store or PolicyMemoryStore(db_path)
        self.agent = agent or PolicyCurationAgent(
            db_path,
            notices_dir,
            kg=self.kg,
            rag=self.rag,
            memory_store=self.memory_store,
        )
        self.connectors: list[PolicySourceConnector] = (
            connectors if connectors is not None else default_connectors()
        )
        self._ensure_tables()

    def _ensure_tables(self) -> None:
        with self.kg._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sync_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS hitl_inbox (
                    inbox_id INTEGER PRIMARY KEY,
                    policy_id TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    primary_region TEXT,
                    primary_domain TEXT,
                    deadline_end TEXT,
                    status TEXT NOT NULL DEFAULT 'auto_passed',
                    guardrail_passed INTEGER NOT NULL,
                    needs_hitl_review INTEGER NOT NULL,
                    hitl_reasons_json TEXT NOT NULL DEFAULT '[]',
                    overlap_warnings_json TEXT NOT NULL DEFAULT '[]',
                    memory_rules_json TEXT NOT NULL DEFAULT '[]',
                    draft_json TEXT,
                    trace_json TEXT NOT NULL DEFAULT '[]',
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_hitl_inbox_status
                    ON hitl_inbox(status, updated_at);
                """
            )

    def _get_meta(self, key: str) -> Optional[str]:
        with self.kg._connect() as conn:
            row = conn.execute(
                "SELECT value FROM sync_meta WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row is not None else None

    def _set_meta(self, key: str, value: str) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self.kg._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_meta (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def _run_agent_for_policy(self, policy_id: str, title: str, source: str) -> dict[str, Any]:
        res = self.agent.run(f"{policy_id} 공고 핵심 요약 및 중복 수혜 확인", max_retries=2)
        sub = self.kg.get_policy_subgraph(policy_id) or {}
        passed = bool(res.get("passed"))
        needs_hitl = bool(res.get("needs_hitl_review"))
        overlap_warnings = list(res.get("overlap_warnings") or [])
        hitl_reasons = list(res.get("hitl_reasons") or [])
        if overlap_warnings and not any("중복" in r for r in hitl_reasons):
            hitl_reasons.append(f"유사·중복 수혜 위험 공고 {len(overlap_warnings)}건 감지")
        if not passed and not hitl_reasons:
            hitl_reasons.append("가드레일 자동 검증 실패 — 사람 검수 필요")

        status = "needs_review" if (needs_hitl or overlap_warnings or not passed) else "auto_passed"
        now = datetime.now(timezone.utc).isoformat()

        with self.kg._connect() as conn:
            conn.execute(
                """
                INSERT INTO hitl_inbox (
                    policy_id, title, source, primary_region, primary_domain, deadline_end,
                    status, guardrail_passed, needs_hitl_review,
                    hitl_reasons_json, overlap_warnings_json, memory_rules_json,
                    draft_json, trace_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(policy_id) DO UPDATE SET
                    title = excluded.title,
                    source = excluded.source,
                    primary_region = excluded.primary_region,
                    primary_domain = excluded.primary_domain,
                    deadline_end = excluded.deadline_end,
                    status = CASE
                        WHEN hitl_inbox.status IN ('approved', 'rejected') THEN hitl_inbox.status
                        ELSE excluded.status
                    END,
                    guardrail_passed = excluded.guardrail_passed,
                    needs_hitl_review = excluded.needs_hitl_review,
                    hitl_reasons_json = excluded.hitl_reasons_json,
                    overlap_warnings_json = excluded.overlap_warnings_json,
                    memory_rules_json = excluded.memory_rules_json,
                    draft_json = excluded.draft_json,
                    trace_json = excluded.trace_json,
                    updated_at = excluded.updated_at
                """,
                (
                    policy_id,
                    title,
                    SOURCE_LABEL_MAP.get(source, source),
                    sub.get("primary_region"),
                    sub.get("primary_domain"),
                    sub.get("deadline_end"),
                    status,
                    int(passed),
                    int(needs_hitl),
                    json.dumps(hitl_reasons, ensure_ascii=False),
                    json.dumps(overlap_warnings, ensure_ascii=False),
                    json.dumps(res.get("memory_rules") or [], ensure_ascii=False),
                    json.dumps(res.get("draft"), ensure_ascii=False) if res.get("draft") else None,
                    json.dumps(res.get("trace") or [], ensure_ascii=False),
                    now,
                ),
            )
        return self._get_inbox_item(policy_id) or {}

    def _get_inbox_item(self, policy_id: str) -> Optional[dict[str, Any]]:
        with self.kg._connect() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_inbox WHERE policy_id = ?", (policy_id,)
            ).fetchone()
        return self._decode_row(row) if row is not None else None

    @staticmethod
    def _decode_row(row: Any) -> dict[str, Any]:
        d = dict(row)
        d["guardrail_passed"] = bool(d["guardrail_passed"])
        d["needs_hitl_review"] = bool(d["needs_hitl_review"])
        d["hitl_reasons"] = json.loads(d.pop("hitl_reasons_json", "[]") or "[]")
        d["overlap_warnings"] = json.loads(d.pop("overlap_warnings_json", "[]") or "[]")
        d["memory_rules"] = json.loads(d.pop("memory_rules_json", "[]") or "[]")
        raw_draft = d.pop("draft_json", None)
        d["draft"] = json.loads(raw_draft) if raw_draft else None
        d["trace"] = json.loads(d.pop("trace_json", "[]") or "[]")
        return d

    def seed_inbox_from_existing(self, limit: int = 10) -> int:
        with self.kg._connect() as conn:
            count = int(conn.execute("SELECT COUNT(*) FROM hitl_inbox").fetchone()[0])
            if count > 0:
                return count
            rows = conn.execute(
                """
                SELECT policy_id, title, source
                FROM policies
                ORDER BY (source = 'existing_11') DESC, policy_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        for r in rows:
            self._run_agent_for_policy(r["policy_id"], r["title"], r["source"])
        return len(rows)

    def sync_and_process(
        self,
        *,
        limit_per_source: int = 3,
        force: bool = False,
        ttl_hours: int = 6,
    ) -> dict[str, Any]:
        self.seed_inbox_from_existing(limit=10)
        last_sync = self._get_meta("last_synced_at")
        if not force and last_sync:
            try:
                dt = datetime.fromisoformat(last_sync)
                if datetime.now(timezone.utc) - dt < timedelta(hours=ttl_hours):
                    return {
                        "skipped": True,
                        "reason": "within_ttl",
                        "last_synced_at": last_sync,
                        "collected": 0,
                        "source_counts": {},
                    }
            except ValueError:
                pass

        manifest: list[dict[str, Any]] = (
            json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if self.manifest_path.exists()
            else []
        )
        known_ids = {str(m["id"]) for m in manifest}
        known_hashes = {str(m.get("content_hash") or "") for m in manifest}

        self.notices_dir.mkdir(parents=True, exist_ok=True)
        newly_added: list[CollectedNotice] = []
        source_counts: dict[str, int] = {}

        for conn_obj in self.connectors:
            fetched = conn_obj.fetch_recent(limit=limit_per_source)
            added_for_src = 0
            for item in fetched:
                if item.policy_id in known_ids or item.content_hash in known_hashes:
                    continue
                fname = f"{item.policy_id}.txt"
                (self.notices_dir / fname).write_text(item.text, encoding="utf-8")
                manifest.append(
                    {
                        "id": item.policy_id,
                        "filename": fname,
                        "title": item.title,
                        "category": item.category,
                        "source": item.source,
                        "content_hash": item.content_hash,
                        "char_count": len(item.text),
                        "split": "live",
                    }
                )
                known_ids.add(item.policy_id)
                known_hashes.add(item.content_hash)
                newly_added.append(item)
                added_for_src += 1
            source_counts[conn_obj.source_label] = added_for_src

        if newly_added and self.manifest_path.exists():
            self.manifest_path.write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            with self.kg._connect() as conn:
                conn.execute("DELETE FROM rag_chunks")
            self.kg.build_from_corpus(self.manifest_path, self.notices_dir)
            self.rag.build_index(self.manifest_path, self.notices_dir)
            self.agent._manifest_filenames = self.agent._load_manifest_filenames()
            for item in newly_added:
                self._run_agent_for_policy(item.policy_id, item.title, item.source)

        now_iso = datetime.now(timezone.utc).isoformat()
        self._set_meta("last_synced_at", now_iso)
        return {
            "skipped": False,
            "last_synced_at": now_iso,
            "collected": len(newly_added),
            "source_counts": source_counts,
        }

    def list_inbox(self) -> dict[str, Any]:
        self.seed_inbox_from_existing(limit=10)
        with self.kg._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM hitl_inbox
                ORDER BY
                    CASE status
                        WHEN 'needs_review' THEN 0
                        WHEN 'auto_passed' THEN 1
                        WHEN 'approved' THEN 2
                        ELSE 3
                    END,
                    updated_at DESC,
                    inbox_id DESC
                """
            ).fetchall()
            mem_rows = conn.execute(
                "SELECT * FROM agent_memories ORDER BY hit_count DESC, memory_id DESC"
            ).fetchall()

        items = [self._decode_row(r) for r in rows]
        counts = {"needs_review": 0, "auto_passed": 0, "approved": 0, "rejected": 0}
        sources: dict[str, int] = {}
        for it in items:
            st = it["status"]
            if st in counts:
                counts[st] += 1
            sources[it["source"]] = sources.get(it["source"], 0) + 1

        return {
            "items": items,
            "stats": {
                "total": len(items),
                **counts,
                "last_synced_at": self._get_meta("last_synced_at"),
                "sources": sources,
            },
            "memories": [dict(m) for m in mem_rows],
        }

    def submit_feedback(
        self,
        *,
        policy_id: str,
        rule_type: RuleType,
        pattern: str,
        guidance: str,
        domain: Optional[str] = None,
        target: Optional[str] = None,
        region: Optional[str] = None,
    ) -> dict[str, Any]:
        rule = self.memory_store.save_feedback(
            rule_type=rule_type,
            pattern=pattern,
            guidance=guidance,
            domain=domain or None,
            target=target or None,
            region=region or None,
            source_policy_id=policy_id,
        )
        existing = self._get_inbox_item(policy_id)
        title = existing["title"] if existing else policy_id
        source = existing["source"] if existing else "지자체"
        updated = self._run_agent_for_policy(policy_id, title, source)
        return {"rule": rule.model_dump(), "item": updated}

    def decide(
        self, policy_id: str, decision: Literal["approved", "rejected"]
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self.kg._connect() as conn:
            cur = conn.execute(
                "UPDATE hitl_inbox SET status = ?, updated_at = ? WHERE policy_id = ?",
                (decision, now, policy_id),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Inbox item not found: {policy_id}")
        item = self._get_inbox_item(policy_id)
        notice_text = self.agent._load_notice_text(policy_id) or ""
        return {"item": item, "notice_text": notice_text}
