"""OpenTelemetry (OTLP) and Langfuse-compatible trace export adapter (v3)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _hex_id(seed: str, length: int) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()[:length]


def _otel_attr(key: str, value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


def export_agent_trace_to_otel(
    run_result: dict[str, Any],
    *,
    service_name: str = "policy-studio-v3",
) -> dict[str, Any]:
    """Convert PolicyCurationAgent.run() trace into an OTLP JSON ExportTraceServiceRequest."""
    request_txt = str(run_result.get("request") or "unknown")
    trace_id = _hex_id(f"trace:{request_txt}:{run_result.get('mode')}", 32)
    root_span_id = _hex_id(f"root:{trace_id}", 16)
    base_ns = int(datetime.now(timezone.utc).timestamp() * 1_000_000_000)

    spans: list[dict[str, Any]] = [
        {
            "traceId": trace_id,
            "spanId": root_span_id,
            "name": f"curation_agent.{run_result.get('mode', 'curation')}",
            "kind": 1,
            "startTimeUnixNano": str(base_ns),
            "endTimeUnixNano": str(base_ns + 5_000_000),
            "attributes": [
                _otel_attr("policy.mode", run_result.get("mode", "curation")),
                _otel_attr("policy.query_scope", run_result.get("query_scope", "global")),
                _otel_attr("policy.passed", bool(run_result.get("passed"))),
                _otel_attr("policy.attempts", int(run_result.get("attempt", 1))),
                _otel_attr("policy.memory_rules_recalled", len(run_result.get("memory_rules", []))),
                _otel_attr("policy.violation_count", len(run_result.get("violations", []))),
            ],
            "status": {
                "code": 1 if run_result.get("passed") else 2,
                "message": "OK" if run_result.get("passed") else "GUARDRAIL_BLOCKED",
            },
        }
    ]

    for idx, step in enumerate(run_result.get("trace", []), start=1):
        node_name = str(step.get("node") or f"step_{idx}")
        span_id = _hex_id(f"span:{trace_id}:{idx}:{node_name}", 16)
        attrs = [
            _otel_attr(f"step.{k}", json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
            for k, v in step.items()
            if k != "node"
        ]
        spans.append(
            {
                "traceId": trace_id,
                "spanId": span_id,
                "parentSpanId": root_span_id,
                "name": f"node.{node_name}",
                "kind": 1,
                "startTimeUnixNano": str(base_ns + idx * 1_000_000),
                "endTimeUnixNano": str(base_ns + (idx + 1) * 1_000_000),
                "attributes": attrs,
                "status": {"code": 1},
            }
        )

    return {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        _otel_attr("service.name", service_name),
                        _otel_attr("service.version", "3.0.0"),
                    ]
                },
                "scopeSpans": [
                    {
                        "scope": {"name": "policy_studio.curation_agent", "version": "3.0.0"},
                        "spans": spans,
                    }
                ],
            }
        ]
    }


def export_sqlite_spans_to_langfuse(
    db_path: Path,
    *,
    run_id: Optional[str] = None,
    limit_traces: int = 20,
) -> dict[str, Any]:
    """Export eval_runs, run_spans, and guardrail_events from SQLite into Langfuse JSON."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        if run_id:
            runs = conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchall()
        else:
            runs = conn.execute(
                "SELECT * FROM eval_runs ORDER BY started_at DESC LIMIT 5"
            ).fetchall()

        traces: list[dict[str, Any]] = []
        observations: list[dict[str, Any]] = []

        for r in runs:
            rid = r["run_id"]
            cases = conn.execute(
                "SELECT * FROM run_cases WHERE run_id = ? ORDER BY case_id LIMIT ?",
                (rid, limit_traces),
            ).fetchall()
            for c in cases:
                cid = c["case_id"]
                tid = f"{rid}:{cid}"
                traces.append(
                    {
                        "id": tid,
                        "name": f"policy_eval.{r['mode']}",
                        "timestamp": r["started_at"],
                        "metadata": {
                            "run_id": rid,
                            "case_id": cid,
                            "policy_name": c["policy_name"],
                            "category": c["category"],
                            "model_id": r["model_id"],
                            "guardrail_passed": bool(c["guardrail_passed"]),
                            "recovered_by_retry": bool(c["recovered_by_retry"]),
                        },
                    }
                )
                spans = conn.execute(
                    "SELECT * FROM run_spans WHERE run_id = ? AND case_id = ? ORDER BY span_id",
                    (rid, cid),
                ).fetchall()
                for sp in spans:
                    observations.append(
                        {
                            "id": f"span-{sp['span_id']}",
                            "traceId": tid,
                            "type": "GENERATION" if "bedrock" in sp["stage"] else "SPAN",
                            "name": sp["stage"],
                            "model": r["model_id"] if "bedrock" in sp["stage"] else None,
                            "usage": {
                                "input": int(sp["input_tokens"]),
                                "output": int(sp["output_tokens"]),
                                "totalCost": float(sp["cost_usd"]),
                            },
                            "metadata": {
                                "status": sp["status"],
                                "latency_ms": int(sp["latency_ms"]),
                            },
                        }
                    )
        return {"traces": traces, "observations": observations}
    finally:
        conn.close()
