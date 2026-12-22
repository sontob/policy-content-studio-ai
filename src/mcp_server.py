"""Standard MCP (Model Context Protocol) tool server for Policy Content Studio v3."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

from .kg_store import PolicyKnowledgeGraph
from .memory_store import PolicyMemoryStore, RuleType
from .vector_rag import HybridPolicyRAG

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "find_related_policies",
        "description": "단건 공고 ID를 기준으로 유사 정책과 중복지원 경합(OVERLAP_RISK) 공고를 조회합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "policy_id": {"type": "string", "description": "공고 ID (예: DEV_01, PBLN_000000000128258)"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["policy_id"],
        },
    },
    {
        "name": "search_by_ontology",
        "description": "지역·대상·분야·혜택·제약·마감월 조건으로 정책 지식그래프(KG)와 SQL을 교차 검색합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "region": {"type": "string"},
                "target": {"type": "string"},
                "domain": {"type": "string"},
                "benefit": {"type": "string"},
                "constraint": {"type": "string"},
                "deadline_month": {"type": "string", "description": "YYYY-MM 형식 (예: 2026-12)"},
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "search_rag",
        "description": "하이브리드 RAG(Dense Vector + BM25 + 2단계 Reranker + KG/SQL 필터)로 원문 조항 청크를 검색합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
                "mode": {"type": "string", "enum": ["hybrid", "vector", "bm25"], "default": "hybrid"},
                "query_scope": {"type": "string", "enum": ["global", "local"], "default": "local"},
                "region": {"type": "string"},
                "target": {"type": "string"},
                "domain": {"type": "string"},
                "deadline_month": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "recall_rules",
        "description": "분야·대상·지역에 해당하는 과거 HITL 장기메모리 검수 규칙을 조회합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "domains": {"type": "array", "items": {"type": "string"}},
                "targets": {"type": "array", "items": {"type": "string"}},
                "regions": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "save_feedback",
        "description": "HITL 검수에서 포착된 필수 단서·금칙 패턴을 장기메모리(agent_memories)에 영구 저장합니다.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rule_type": {"type": "string", "enum": ["parenthetical_caveat", "required_clause", "forbidden_pattern"]},
                "pattern": {"type": "string"},
                "guidance": {"type": "string"},
                "domain": {"type": "string"},
                "target": {"type": "string"},
                "region": {"type": "string"},
                "source_policy_id": {"type": "string"},
            },
            "required": ["rule_type", "pattern", "guidance"],
        },
    },
]


class PolicyMCPServer:
    """Lightweight JSON-RPC 2.0 MCP server exposing KG, Hybrid RAG, and HITL Memory tools."""

    SERVER_NAME = "policy-studio-v3-mcp"
    PROTOCOL_VERSION = "2025-11-25"

    def __init__(
        self,
        db_path: Path,
        *,
        kg: Optional[PolicyKnowledgeGraph] = None,
        rag: Optional[HybridPolicyRAG] = None,
        memory_store: Optional[PolicyMemoryStore] = None,
    ) -> None:
        self.db_path = db_path
        self.kg = kg or PolicyKnowledgeGraph(db_path)
        self.rag = rag or HybridPolicyRAG(db_path)
        self.memory_store = memory_store or PolicyMemoryStore(db_path)
        self._handlers: dict[str, Callable[..., Any]] = {
            "find_related_policies": self._tool_find_related,
            "search_by_ontology": self._tool_search_ontology,
            "search_rag": self._tool_search_rag,
            "recall_rules": self._tool_recall_rules,
            "save_feedback": self._tool_save_feedback,
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return list(TOOL_SCHEMAS)

    def _tool_find_related(self, *, policy_id: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.kg.find_related_policies(policy_id, top_k=top_k)

    def _tool_search_ontology(self, **kwargs: Any) -> list[dict[str, Any]]:
        return self.kg.search_by_ontology(**kwargs)

    def _tool_search_rag(
        self,
        *,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        query_scope: str = "local",
        region: Optional[str] = None,
        target: Optional[str] = None,
        domain: Optional[str] = None,
        deadline_month: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        hits = self.rag.search(
            query,
            top_k=top_k,
            mode=mode,  # type: ignore[arg-type]
            query_scope=query_scope,  # type: ignore[arg-type]
            region=region,
            target=target,
            domain=domain,
            deadline_month=deadline_month,
        )
        return [h.model_dump() for h in hits]

    def _tool_recall_rules(
        self,
        *,
        domains: Optional[list[str]] = None,
        targets: Optional[list[str]] = None,
        regions: Optional[list[str]] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        rules = self.memory_store.recall_rules(
            domains=domains,
            targets=targets,
            regions=regions,
            limit=limit,
        )
        return [r.model_dump() for r in rules]

    def _tool_save_feedback(
        self,
        *,
        rule_type: RuleType,
        pattern: str,
        guidance: str,
        domain: Optional[str] = None,
        target: Optional[str] = None,
        region: Optional[str] = None,
        source_policy_id: Optional[str] = None,
    ) -> dict[str, Any]:
        saved = self.memory_store.save_feedback(
            rule_type=rule_type,
            pattern=pattern,
            guidance=guidance,
            domain=domain,
            target=target,
            region=region,
            source_policy_id=source_policy_id,
        )
        return saved.model_dump()

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if name not in self._handlers:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            }
        try:
            result = self._handlers[name](**(arguments or {}))
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                "structuredContent": {"result": result},
            }
        except Exception as exc:
            return {
                "isError": True,
                "content": [{"type": "text", "text": f"Tool error ({name}): {exc}"}],
            }

    def handle_jsonrpc(self, request: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Process a single MCP JSON-RPC 2.0 request."""
        req_id = request.get("id")
        method = request.get("method")
        params = request.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "initialize":
            result = {
                "protocolVersion": self.PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": self.SERVER_NAME, "version": "3.0.0"},
            }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}
        if method == "tools/call":
            tool_res = self.call_tool(
                str(params.get("name") or ""),
                params.get("arguments") or {},
            )
            return {"jsonrpc": "2.0", "id": req_id, "result": tool_res}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def serve_stdio(self) -> None:
        """Run blocking JSON-RPC 2.0 loop over stdin/stdout for MCP clients."""
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                resp = self.handle_jsonrpc(req)
            except json.JSONDecodeError as exc:
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    db_path = Path(__file__).resolve().parents[1] / "data" / "policy_kg.db"
    PolicyMCPServer(db_path).serve_stdio()


if __name__ == "__main__":
    main()
