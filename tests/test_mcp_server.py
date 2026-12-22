"""Offline unit tests for standard MCP (Model Context Protocol) tool server."""

from __future__ import annotations

import json
from pathlib import Path

from src.kg_store import PolicyKnowledgeGraph
from src.mcp_server import PolicyMCPServer
from src.vector_rag import HybridPolicyRAG

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data" / "corpus" / "all_manifest.json"
NOTICES_DIR = ROOT / "data" / "corpus" / "notices"


def _build_server(tmp_path: Path) -> PolicyMCPServer:
    db_path = tmp_path / "mcp_test.db"
    kg = PolicyKnowledgeGraph(db_path)
    kg.build_from_corpus(MANIFEST_PATH, NOTICES_DIR)
    rag = HybridPolicyRAG(db_path)
    rag.build_index(MANIFEST_PATH, NOTICES_DIR)
    return PolicyMCPServer(db_path, kg=kg, rag=rag)


def test_mcp_initialize_and_list_tools(tmp_path: Path) -> None:
    srv = _build_server(tmp_path)
    init_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "policy-studio-v3-mcp"

    list_resp = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert names == {
        "find_related_policies",
        "search_by_ontology",
        "search_rag",
        "recall_rules",
        "save_feedback",
    }


def test_mcp_kg_and_rag_tool_calls(tmp_path: Path) -> None:
    srv = _build_server(tmp_path)
    rel_resp = srv.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "find_related_policies", "arguments": {"policy_id": "DEV_01", "top_k": 3}},
        }
    )
    assert rel_resp is not None
    assert rel_resp["result"]["isError"] is False
    rel_data = rel_resp["result"]["structuredContent"]["result"]
    assert len(rel_data) > 0

    rag_resp = srv.call_tool(
        "search_rag",
        {"query": "청년 월세 지원", "top_k": 3, "query_scope": "local"},
    )
    assert rag_resp["isError"] is False
    hits = json.loads(rag_resp["content"][0]["text"])
    assert len(hits) == 3


def test_mcp_hitl_memory_save_and_recall_roundtrip(tmp_path: Path) -> None:
    srv = _build_server(tmp_path)
    save_res = srv.call_tool(
        "save_feedback",
        {
            "rule_type": "parenthetical_caveat",
            "pattern": "주민등록 포함",
            "guidance": "괄호 단서 유지",
            "domain": "금융·자금",
            "target": "청년",
        },
    )
    assert save_res["isError"] is False

    rec_res = srv.call_tool("recall_rules", {"domains": ["금융·자금"], "targets": ["청년"]})
    assert rec_res["isError"] is False
    rules = rec_res["structuredContent"]["result"]
    assert len(rules) == 1
    assert rules[0]["pattern"] == "주민등록 포함"


def test_mcp_unknown_tool_and_method_errors(tmp_path: Path) -> None:
    srv = _build_server(tmp_path)
    bad_tool = srv.call_tool("nonexistent_tool", {})
    assert bad_tool["isError"] is True

    bad_method = srv.handle_jsonrpc({"jsonrpc": "2.0", "id": 9, "method": "unknown/method"})
    assert bad_method is not None
    assert bad_method["error"]["code"] == -32601
