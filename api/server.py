"""FastAPI server exposing v2 KG, Hybrid RAG, LangGraph Curation Agent, HITL memory, and /analyze."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.bedrock_client import BedrockFactExtractor
from src.curation_agent import GRAPH_BACKEND, PolicyCurationAgent
from src.db import EvalDatabase
from src.guardrails import validate_fact_table
from src.inbox_pipeline import AutonomousPolicyPipeline
from src.kg_store import PolicyKnowledgeGraph
from src.korea_regions import extract_sub_region
from src.memory_store import PolicyMemoryStore, RuleType
from src.ontology import extract_policy_profile
from src.retriever import chunk_notice, retrieve_evidence
from src.schema import (
    ApplySection,
    BenefitSection,
    FactAmount,
    FactEntry,
    PolicyFactTable,
    WhoSection,
)
from src.vector_rag import HybridPolicyRAG

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = BASE_DIR / "data" / "policy_kg.db"
DEFAULT_NOTICES_DIR = BASE_DIR / "data" / "corpus" / "notices"
_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "vector", "bm25"] = "hybrid"
    query_scope: Literal["global", "local"] = "local"
    region: Optional[str] = None
    target: Optional[str] = None
    domain: Optional[str] = None


class AgentCurateRequest(BaseModel):
    request: str = Field(..., min_length=2, max_length=1000)
    max_retries: int = Field(default=2, ge=0, le=5)


class HitlFeedbackRequest(BaseModel):
    rule_type: RuleType
    pattern: str = Field(..., min_length=1, max_length=200)
    guidance: str = Field(..., min_length=1, max_length=500)
    domain: Optional[str] = None
    target: Optional[str] = None
    region: Optional[str] = None
    source_policy_id: Optional[str] = None


class AnalyzeRequest(BaseModel):
    notice_text: str = Field(..., min_length=80)
    policy_hint: Optional[str] = None
    async_mode: bool = False


class InboxSyncRequest(BaseModel):
    force: bool = False
    limit_per_source: int = Field(default=3, ge=1, le=10)
    ttl_hours: int = Field(default=6, ge=1, le=72)


class InboxDecisionRequest(BaseModel):
    decision: Literal["approved", "rejected"]


class ProxyLlmRequest(BaseModel):
    system: str = Field(..., min_length=1)
    user: str = Field(..., min_length=1)
    model: Optional[str] = None
    max_tokens: int = Field(default=2048, ge=64, le=16000)


def _deterministic_fact_table(notice_text: str, policy_hint: Optional[str] = None) -> PolicyFactTable:
    """Build a zero-cost, quote-grounded PolicyFactTable from raw notice text."""
    content_hash = hashlib.sha256(notice_text.encode("utf-8")).hexdigest()
    profile = extract_policy_profile(
        {
            "id": f"ADHOC_{content_hash[:8]}",
            "title": policy_hint or "",
            "split": "adhoc",
            "source": "v1-bridge",
            "content_hash": content_hash,
        },
        notice_text,
    )
    lines = [ln.strip() for ln in notice_text.splitlines() if len(ln.strip()) >= 6]
    first_line = lines[0] if lines else notice_text.strip()[:80]
    quote_base = first_line[:90]

    who_all: list[FactEntry] = []
    for label, quote in profile.constraints[:3]:
        who_all.append(
            FactEntry(
                text=f"{label} 조건 확인",
                quote=quote[:90],
                scope="key",
            )
        )
    if not who_all:
        who_all.append(
            FactEntry(
                text=f"{', '.join(profile.targets[:2])} 대상",
                quote=quote_base,
                scope="head",
            )
        )

    amount_entry: Optional[FactAmount] = None
    if profile.max_amount_krw:
        man_won = profile.max_amount_krw // 10_000
        amt_text = f"최대 {man_won}만 원" if man_won >= 1 else f"최대 {profile.max_amount_krw}원"
        amt_quote = quote_base
        for ln in lines:
            if any(tok in ln for tok in ("원", "만원", "백만원", "억원")):
                amt_quote = ln[:90]
                break
        amount_entry = FactAmount(
            label=profile.benefits[0][:10] if profile.benefits else "지원금",
            text=amt_text,
            quote=amt_quote,
        )

    deadline_entry: Optional[FactEntry] = None
    if profile.deadline_end:
        dl_quote = quote_base
        for ln in lines:
            if any(tok in ln for tok in ("마감", "접수", "기간", "까지", "202")):
                dl_quote = ln[:90]
                break
        deadline_entry = FactEntry(
            text=f"{profile.deadline_end}까지",
            quote=dl_quote,
        )

    headline = f"{', '.join(profile.regions[:2])} {', '.join(profile.targets[:2])}".strip() or "정책 대상자"
    return PolicyFactTable(
        policy=(policy_hint or profile.title or "정책 공고")[:60],
        issuer=profile.issuer,
        who=WhoSection(headline=headline[:32], all=who_all),
        benefit=BenefitSection(
            headline=", ".join(profile.benefits[:2])[:24],
            amount=amount_entry,
        ),
        apply=ApplySection(deadline=deadline_entry),
    )


def create_app(
    db_path: Optional[Path] = None,
    notices_dir: Optional[Path] = None,
    *,
    extractor: Optional[Any] = None,
) -> FastAPI:
    """Create FastAPI application backed by v2 SQLite KG/RAG/Agent/Memory stores."""
    resolved_db = Path(db_path or os.getenv("V2_DB_PATH") or DEFAULT_DB_PATH)
    resolved_notices = Path(
        notices_dir or os.getenv("V2_NOTICES_DIR") or DEFAULT_NOTICES_DIR
    )

    kg = PolicyKnowledgeGraph(resolved_db)
    kg.load_from_db()

    rag = HybridPolicyRAG(resolved_db)
    rag_chunks = rag.load_index()

    memory_store = PolicyMemoryStore(resolved_db)
    with memory_store._connect() as conn:
        mem_count = int(conn.execute("SELECT COUNT(*) FROM agent_memories").fetchone()[0])
    if mem_count == 0:
        memory_store.seed_default_hitl_memories()

    EvalDatabase(resolved_db)
    with memory_store._connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS product_feature_requests (
                req_id INTEGER PRIMARY KEY,
                step TEXT NOT NULL,
                capability_key TEXT NOT NULL,
                sample_request TEXT NOT NULL,
                policy_id TEXT,
                hit_count INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                UNIQUE(step, capability_key)
            );
            CREATE TABLE IF NOT EXISTS user_feedbacks (
                fb_id INTEGER PRIMARY KEY,
                screen TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                include_log INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );
            """
        )
    agent = PolicyCurationAgent(
        resolved_db,
        resolved_notices,
        kg=kg,
        rag=rag,
        memory_store=memory_store,
    )
    pipeline = AutonomousPolicyPipeline(
        resolved_db,
        resolved_notices,
        kg=kg,
        rag=rag,
        memory_store=memory_store,
        agent=agent,
    )
    fact_extractor = extractor
    analysis_cache: dict[str, dict[str, Any]] = {}
    curation_cache: list[dict[str, Any]] = []

    app = FastAPI(
        title="Policy Content Studio v2 Intelligence API",
        version="2.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        with memory_store._connect() as conn:
            policies_count = int(conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0])
            memories_count = int(conn.execute("SELECT COUNT(*) FROM agent_memories").fetchone()[0])
        return {
            "status": "ok",
            "db_path": str(resolved_db),
            "graph_backend": GRAPH_BACKEND,
            "policies": policies_count,
            "kg_nodes": kg.graph.number_of_nodes(),
            "kg_edges": kg.graph.number_of_edges(),
            "rag_chunks": rag_chunks,
            "memory_rules": memories_count,
        }

    @app.get("/kg/stats")
    def kg_stats() -> dict[str, Any]:
        with kg._connect() as conn:
            policies_count = int(conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0])
            node_rows = conn.execute(
                "SELECT DISTINCT node_type, label FROM kg_nodes ORDER BY node_type, label"
            ).fetchall()
        by_type: dict[str, list[str]] = {}
        for row in node_rows:
            by_type.setdefault(row["node_type"], []).append(row["label"])
        return {
            "policies": policies_count,
            "nodes": kg.graph.number_of_nodes(),
            "edges": kg.graph.number_of_edges(),
            "regions": by_type.get("Region", []),
            "targets": by_type.get("TargetGroup", []),
            "domains": by_type.get("Domain", []),
            "constraints": by_type.get("Constraint", []),
        }

    @app.get("/kg/policies")
    def kg_policies(
        region: Optional[str] = Query(default=None),
        target: Optional[str] = Query(default=None),
        domain: Optional[str] = Query(default=None),
        constraint: Optional[str] = Query(default=None),
        deadline_month: Optional[str] = Query(default=None),
        limit: int = Query(default=20, ge=1, le=200),
    ) -> dict[str, Any]:
        items = kg.search_by_ontology(
            region=region or None,
            target=target or None,
            domain=domain or None,
            constraint=constraint or None,
            deadline_month=deadline_month or None,
            limit=limit,
        )
        for item in items:
            item["sub_region"] = extract_sub_region(
                item.get("primary_region"),
                item.get("title"),
                item.get("issuer"),
                item.get("executor"),
            )
        return {"count": len(items), "items": items}

    @app.get("/kg/policies/{policy_id}/related")
    def kg_related(policy_id: str, top_k: int = Query(default=5, ge=1, le=20)) -> dict[str, Any]:
        sub = kg.get_policy_subgraph(policy_id)
        if not sub:
            raise HTTPException(status_code=404, detail="Policy not found")
        related = kg.find_related_policies(policy_id, top_k=top_k)
        return {"policy": sub, "related": related}

    @app.get("/kg/policies/{policy_id}/text")
    def kg_policy_text(policy_id: str) -> dict[str, Any]:
        sub = kg.get_policy_subgraph(policy_id)
        if not sub:
            raise HTTPException(status_code=404, detail="Policy not found")
        text = agent._load_notice_text(policy_id)
        if not text:
            raise HTTPException(status_code=404, detail="Notice text file not found")
        return {
            "policy_id": policy_id,
            "title": sub.get("title") or policy_id,
            "text": text,
        }

    @app.post("/rag/search")
    def rag_search(req: RagSearchRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        policy_ids: Optional[set[str]] = None
        if req.region or req.target or req.domain:
            filtered = kg.search_by_ontology(
                region=req.region or None,
                target=req.target or None,
                domain=req.domain or None,
                limit=200,
            )
            policy_ids = {item["policy_id"] for item in filtered}
            if not policy_ids:
                return {
                    "query": req.query,
                    "mode": req.mode,
                    "query_scope": req.query_scope,
                    "candidate_count": 0,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "hits": [],
                }
        hits = rag.search(
            req.query,
            top_k=req.top_k,
            mode=req.mode,
            query_scope=req.query_scope,
            use_reranker=True,
            policy_ids=policy_ids,
        )
        return {
            "query": req.query,
            "mode": req.mode,
            "query_scope": req.query_scope,
            "candidate_count": len(policy_ids) if policy_ids is not None else len(rag._records),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "hits": [h.model_dump() for h in hits],
        }

    @app.post("/agent/curate")
    def agent_curate(req: AgentCurateRequest) -> dict[str, Any]:
        t0 = time.perf_counter()
        result = agent.run(req.request, max_retries=req.max_retries)
        return {
            "request": result.get("request"),
            "mode": result.get("mode"),
            "query_scope": result.get("query_scope"),
            "target_policy_id": result.get("target_policy_id"),
            "filters": result.get("filters", {}),
            "candidate_policies": result.get("candidate_policies", []),
            "overlap_warnings": result.get("overlap_warnings", []),
            "memory_rules": result.get("memory_rules", []),
            "rag_evidence": result.get("rag_evidence", []),
            "draft": result.get("draft"),
            "violations": result.get("violations", []),
            "attempt": result.get("attempt", 1),
            "passed": bool(result.get("passed")),
            "needs_hitl_review": bool(result.get("needs_hitl_review")),
            "hitl_reasons": result.get("hitl_reasons", []),
            "escalated": bool(result.get("escalated")),
            "model_used": result.get("model_used", ""),
            "trace": result.get("trace", []),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    @app.get("/hitl/memories")
    def hitl_memories() -> dict[str, Any]:
        with memory_store._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM agent_memories
                ORDER BY hit_count DESC, memory_id DESC
                """
            ).fetchall()
        return {"items": [dict(r) for r in rows]}

    @app.post("/hitl/feedback")
    def hitl_feedback(req: HitlFeedbackRequest) -> dict[str, Any]:
        rule = memory_store.save_feedback(
            rule_type=req.rule_type,
            pattern=req.pattern,
            guidance=req.guidance,
            domain=req.domain or None,
            target=req.target or None,
            region=req.region or None,
            source_policy_id=req.source_policy_id or None,
        )
        return {"saved": True, "rule": rule.model_dump()}

    @app.post("/hitl/analyze-edits")
    def hitl_analyze_edits(payload: dict[str, Any]) -> dict[str, Any]:
        rules = memory_store.analyze_implicit_feedback(
            original_script=str(payload.get("original_script") or ""),
            approved_script=str(payload.get("approved_script") or ""),
            original_screen=str(payload.get("original_screen") or ""),
            approved_screen=str(payload.get("approved_screen") or ""),
            rejected_scripts=[
                str(x) for x in (payload.get("rejected_scripts") or []) if str(x).strip()
            ],
            policy_ids=[str(x) for x in (payload.get("policy_ids") or []) if str(x).strip()],
            domain=str(payload.get("domain") or "").strip() or None,
            region=str(payload.get("region") or "").strip() or None,
            stage=str(payload.get("stage") or "step2_script").strip() or "step2_script",
            selection_diff=str(payload.get("selection_diff") or "").strip() or None,
        )
        return {
            "analyzed": True,
            "saved_count": len(rules),
            "rules": [r.model_dump() for r in rules],
        }

    @app.post("/telemetry/feature-gap")
    def telemetry_feature_gap(payload: dict[str, Any]) -> dict[str, Any]:
        step = str(payload.get("step") or "step5_ai_edit").strip()[:60]
        capability_key = str(payload.get("capability_key") or "custom").strip()[:80]
        sample_request = str(payload.get("sample_request") or "").strip()[:300]
        policy_id = str(payload.get("policy_id") or "").strip() or None
        if not sample_request:
            raise HTTPException(status_code=400, detail="sample_request is required")
        now = datetime.now(timezone.utc).isoformat()
        with memory_store._connect() as conn:
            conn.execute(
                """
                INSERT INTO product_feature_requests (
                    step, capability_key, sample_request, policy_id, hit_count, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 1, ?, ?)
                ON CONFLICT(step, capability_key) DO UPDATE SET
                    hit_count = product_feature_requests.hit_count + 1,
                    sample_request = excluded.sample_request,
                    policy_id = COALESCE(excluded.policy_id, product_feature_requests.policy_id),
                    updated_at = excluded.updated_at
                """,
                (step, capability_key, sample_request, policy_id, now, now),
            )
            row = conn.execute(
                "SELECT hit_count FROM product_feature_requests WHERE step = ? AND capability_key = ?",
                (step, capability_key),
            ).fetchone()
        return {
            "recorded": True,
            "step": step,
            "capability_key": capability_key,
            "hit_count": int(row["hit_count"]) if row else 1,
        }

    @app.post("/telemetry/feedback")
    def telemetry_feedback(payload: dict[str, Any]) -> dict[str, Any]:
        screen = str(payload.get("screen") or "그 밖").strip()[:80]
        kind = str(payload.get("kind") or "의견").strip()[:40]
        text = str(payload.get("text") or "").strip()[:2000]
        include_log = int(bool(payload.get("include_log")))
        if not text:
            raise HTTPException(status_code=400, detail="text is required")
        now = datetime.now(timezone.utc).isoformat()
        with memory_store._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO user_feedbacks (screen, kind, text, include_log, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (screen, kind, text, include_log, now),
            )
            fb_id = int(cur.lastrowid or 0)
        return {"saved": True, "fb_id": fb_id}

    @app.get("/telemetry/summary")
    def telemetry_summary() -> dict[str, Any]:
        with memory_store._connect() as conn:
            gaps = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM product_feature_requests ORDER BY hit_count DESC, updated_at DESC LIMIT 30"
                ).fetchall()
            ]
            feedbacks = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM user_feedbacks ORDER BY fb_id DESC LIMIT 30"
                ).fetchall()
            ]
        return {"feature_requests": gaps, "user_feedbacks": feedbacks}

    @app.get("/hitl/queue")
    def hitl_queue() -> dict[str, Any]:
        with memory_store._connect() as conn:
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='hitl_review_queue'"
            ).fetchone()
            if not tbl:
                return {"items": []}
            rows = conn.execute(
                """
                SELECT * FROM hitl_review_queue
                ORDER BY queue_id DESC
                LIMIT 50
                """
            ).fetchall()
        items: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["reasons"] = json.loads(d.pop("reasons_json", "[]") or "[]")
            d["missing_caveats"] = json.loads(d.pop("missing_caveats_json", "[]") or "[]")
            items.append(d)
        return {"items": items}

    @app.post("/analyze")
    def analyze_notice(req: AnalyzeRequest) -> dict[str, Any]:
        notice_text = req.notice_text.strip()
        content_hash = hashlib.sha256(notice_text.encode("utf-8")).hexdigest()
        job_id = content_hash[:12]

        if job_id not in analysis_cache:
            active_extractor = fact_extractor or BedrockFactExtractor()
            extraction = active_extractor.extract_with_retry(notice_text)
            table = extraction.fact_table
            passed = extraction.passed
            attempts = extraction.attempts
            model_id = extraction.model_id
            violations = [v.model_dump() for v in extraction.violations]

            evidence_matches: list[dict[str, Any]] = []
            if table is not None:
                chunks = chunk_notice(notice_text)
                for path, entry in table.iter_entries():
                    top = retrieve_evidence(entry.quote, chunks, top_k=1)
                    evidence_matches.append(
                        {
                            "section_path": path,
                            "chunk_id": top[0].chunk_id if top else None,
                            "score": top[0].score if top else 0.0,
                        }
                    )

            analysis_cache[job_id] = {
                "job_id": job_id,
                "content_hash": content_hash,
                "status": "completed",
                "passed": passed,
                "attempts": attempts,
                "model_id": model_id,
                "fact_table": table.model_dump() if table is not None else None,
                "evidence_matches": evidence_matches,
                "violations": violations,
            }

        payload = analysis_cache[job_id]
        if req.async_mode:
            return {"job_id": job_id, "content_hash": content_hash, "status": "queued"}
        return payload

    @app.get("/results/{job_id}")
    def get_analysis_result(job_id: str) -> dict[str, Any]:
        clean = job_id.strip().lower()
        if not _JOB_ID_RE.match(clean):
            raise HTTPException(status_code=400, detail="Invalid job_id format")
        if clean not in analysis_cache:
            return {"job_id": clean, "status": "pending"}
        return analysis_cache[clean]

    @app.get("/inbox")
    def get_inbox() -> dict[str, Any]:
        return pipeline.list_inbox()

    @app.post("/inbox/sync")
    def sync_inbox(req: InboxSyncRequest) -> dict[str, Any]:
        return pipeline.sync_and_process(
            limit_per_source=req.limit_per_source,
            force=req.force,
            ttl_hours=req.ttl_hours,
        )

    @app.post("/inbox/{policy_id}/feedback")
    def inbox_feedback(policy_id: str, req: HitlFeedbackRequest) -> dict[str, Any]:
        return pipeline.submit_feedback(
            policy_id=policy_id,
            rule_type=req.rule_type,
            pattern=req.pattern,
            guidance=req.guidance,
            domain=req.domain,
            target=req.target,
            region=req.region,
        )

    @app.post("/inbox/{policy_id}/decision")
    def inbox_decision(policy_id: str, req: InboxDecisionRequest) -> dict[str, Any]:
        try:
            return pipeline.decide(policy_id, req.decision)
        except KeyError:
            raise HTTPException(status_code=404, detail="Inbox item not found")

    @app.post("/topic/select")
    def topic_select(payload: dict[str, Any]) -> dict[str, Any]:
        topic = str(payload.get("topic") or "").strip()
        raw_limit = payload.get("limit")
        limit = 40 if raw_limit is None else int(raw_limit)
        all_policies = kg.search_by_ontology(limit=max(limit, 5000))
        for item in all_policies:
            item["sub_region"] = extract_sub_region(
                item.get("primary_region"),
                item.get("title"),
                item.get("issuer"),
                item.get("executor"),
            )
        filters = agent._parse_filters(topic) if topic else {}

        selected_ids: list[str] = []
        if topic:
            onto_matches = kg.search_by_ontology(
                region=filters.get("region"),
                target=filters.get("target"),
                domain=filters.get("domain"),
                constraint=filters.get("constraint"),
                deadline_month=filters.get("deadline_month"),
                limit=12,
            )
            onto_ids = [m["policy_id"] for m in onto_matches]
            rag_hits = rag.search(
                topic,
                top_k=8,
                mode="hybrid",
                query_scope="global",
                use_reranker=True,
                policy_ids=set(onto_ids) if onto_ids else None,
            )
            for h in rag_hits:
                if h.policy_id not in selected_ids:
                    selected_ids.append(h.policy_id)
                if len(selected_ids) >= 4:
                    break
            for pid in onto_ids:
                if pid not in selected_ids:
                    selected_ids.append(pid)
                if len(selected_ids) >= 4:
                    break

        selected_set = set(selected_ids)
        selected_policies = [p for p in all_policies if p["policy_id"] in selected_set]
        other_candidates = [p for p in all_policies if p["policy_id"] not in selected_set]
        other_policies = other_candidates[:limit] if limit > 0 else other_candidates

        overlap_warnings: list[dict[str, Any]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for pid in selected_ids:
            for rel in kg.find_related_policies(pid, top_k=5):
                if rel.get("overlap_risk") and rel["policy_id"] in selected_set:
                    pair = tuple(sorted((pid, rel["policy_id"])))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        overlap_warnings.append(rel)

        return {
            "topic": topic,
            "filters": filters,
            "selected_ids": selected_ids,
            "selected_policies": selected_policies,
            "other_policies": other_policies,
            "overlap_warnings": overlap_warnings,
        }

    @app.post("/policies/bundle-text")
    def bundle_policy_texts(payload: dict[str, Any]) -> dict[str, Any]:
        policy_ids = [str(x).strip() for x in (payload.get("policy_ids") or []) if str(x).strip()]
        if not policy_ids:
            raise HTTPException(status_code=400, detail="policy_ids is required")

        parts: list[str] = []
        titles: list[str] = []
        regions: list[str] = []
        targets: list[str] = []
        overlap_warnings: list[dict[str, Any]] = []
        selected_set = set(policy_ids)

        for pid in policy_ids:
            sub = kg.get_policy_subgraph(pid)
            title = (sub or {}).get("title") or pid
            if sub:
                for rg in sub.get("regions") or []:
                    if rg and rg not in regions:
                        regions.append(rg)
                for tg in sub.get("targets") or []:
                    if tg and tg not in targets:
                        targets.append(tg)
            txt = agent._load_notice_text(pid)
            if txt:
                titles.append(title)
                parts.append(f"[{title} ({pid})]\n{txt}")
            for rel in kg.find_related_policies(pid, top_k=5):
                if rel.get("overlap_risk") and (len(policy_ids) == 1 or rel["policy_id"] in selected_set):
                    overlap_warnings.append(rel)

        if not parts:
            raise HTTPException(status_code=404, detail="Selected policy texts not found")

        combined_title = titles[0] if len(titles) == 1 else f"{titles[0]} 외 {len(titles) - 1}건 묶음"
        region_part = " · ".join(regions) if regions else ""
        target_part = ", ".join(targets) if targets else ""
        target_audience = f"{region_part} {target_part}".strip()
        hitl_reasons: list[str] = []
        if overlap_warnings:
            hitl_reasons.append(f"중복 수혜 위험 공고 {len(overlap_warnings)}건 감지")
        if len(policy_ids) > 1:
            hitl_reasons.append(f"다문서 {len(policy_ids)}건 묶음 대본 — 조건 혼동 여부 검수 권장")

        return {
            "title": combined_title,
            "text": "\n\n---\n\n".join(parts),
            "policy_ids": policy_ids,
            "target_audience": target_audience,
            "overlap_warnings": overlap_warnings,
            "hitl_reasons": hitl_reasons,
        }

    @app.get("/curations")
    def list_curations() -> dict[str, Any]:
        if not curation_cache:
            topics = [
                ("cur_youth_housing", "경기도 청년 주거·월세 지원 묶음", "청년 주거 월세 지원 정책 모아줘"),
                ("cur_sme_export", "중소기업 수출·해외진출 지원 묶음", "중소기업 수출 해외진출 지원 사업 모아줘"),
                ("cur_startup_biz", "창업·사업화 지원사업 묶음", "창업 예비창업 사업화 지원 정책 모아줘"),
            ]
            for cid, label, query in topics:
                res = agent.run(query, max_retries=1)
                curation_cache.append(
                    {
                        "curation_id": cid,
                        "topic": label,
                        "query": query,
                        "passed": bool(res.get("passed")),
                        "needs_hitl_review": bool(res.get("needs_hitl_review")),
                        "hitl_reasons": res.get("hitl_reasons", []),
                        "overlap_warnings": res.get("overlap_warnings", []),
                        "selected_policy_ids": (res.get("draft") or {}).get("selected_policy_ids", []),
                        "draft": res.get("draft"),
                    }
                )
        return {"items": curation_cache}

    @app.post("/proxy/llm")
    def proxy_llm(req: ProxyLlmRequest) -> dict[str, Any]:
        if os.getenv("USE_BEDROCK_PROXY") == "1":
            import boto3  # type: ignore[import-not-found]

            model_id = req.model or os.getenv(
                "BEDROCK_MODEL_ID", "au.anthropic.claude-haiku-4-5-20251001-v1:0"
            )
            client = boto3.client("bedrock-runtime")
            resp = client.converse(
                modelId=model_id,
                system=[{"text": req.system}],
                messages=[{"role": "user", "content": [{"text": req.user}]}],
                inferenceConfig={"maxTokens": req.max_tokens},
            )
            blocks = resp.get("output", {}).get("message", {}).get("content", [])
            text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
            return {"text": text, "provider": "bedrock", "model": model_id}
        raise HTTPException(
            status_code=503,
            detail="Cloud LLM proxy is not configured (set USE_BEDROCK_PROXY=1 on backend)",
        )

    return app


app = create_app()
