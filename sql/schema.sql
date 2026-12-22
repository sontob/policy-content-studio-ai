-- Operational telemetry and structured fact storage schema
-- SQLite DDL (local telemetry); for PostgreSQL (AWS RDS), map INTEGER PRIMARY KEY to BIGINT GENERATED ALWAYS AS IDENTITY

CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    mode TEXT NOT NULL,
    model_id TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    started_at TEXT NOT NULL,
    case_count INTEGER NOT NULL,
    zero_hallucination_doc_rate REAL NOT NULL,
    guardrail_pass_rate REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    total_cost_usd REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS run_cases (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    policy_name TEXT NOT NULL,
    category TEXT NOT NULL,
    attempts INTEGER NOT NULL,
    guardrail_passed INTEGER NOT NULL,
    zero_hallucination INTEGER NOT NULL,
    recovered_by_retry INTEGER NOT NULL,
    required_number_recall REAL NOT NULL,
    required_keyword_recall REAL NOT NULL,
    latency_ms INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    PRIMARY KEY (run_id, case_id),
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

CREATE TABLE IF NOT EXISTS run_spans (
    span_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    latency_ms INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    model_id TEXT,
    escalated INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

CREATE TABLE IF NOT EXISTS guardrail_events (
    event_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    field_path TEXT NOT NULL,
    rule TEXT NOT NULL,
    detail TEXT NOT NULL,
    severity TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

CREATE TABLE IF NOT EXISTS fact_entries (
    entry_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    section_path TEXT NOT NULL,
    text TEXT NOT NULL,
    note TEXT,
    limits INTEGER NOT NULL,
    quote TEXT NOT NULL,
    matched_chunk_id TEXT,
    evidence_score REAL,
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

CREATE TABLE IF NOT EXISTS human_feedback (
    feedback_id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    section_path TEXT NOT NULL,
    before_text TEXT NOT NULL,
    after_text TEXT NOT NULL,
    reason TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES eval_runs(run_id)
);

-- Policy Ontology & Knowledge Graph tables (v3 extension)
CREATE TABLE IF NOT EXISTS policies (
    policy_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    split TEXT NOT NULL,
    source TEXT NOT NULL,
    issuer TEXT,
    executor TEXT,
    primary_region TEXT,
    primary_domain TEXT,
    deadline_start TEXT,
    deadline_end TEXT,
    deadline_month TEXT,
    max_amount_krw INTEGER,
    has_duplicate_ban INTEGER NOT NULL DEFAULT 0,
    has_self_pay INTEGER NOT NULL DEFAULT 0,
    content_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kg_nodes (
    node_id TEXT PRIMARY KEY,
    node_type TEXT NOT NULL,
    label TEXT NOT NULL,
    props_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS kg_edges (
    edge_id INTEGER PRIMARY KEY,
    src_id TEXT NOT NULL,
    rel_type TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    evidence_quote TEXT,
    FOREIGN KEY (src_id) REFERENCES kg_nodes(node_id),
    FOREIGN KEY (dst_id) REFERENCES kg_nodes(node_id)
);

CREATE INDEX IF NOT EXISTS idx_kg_nodes_type ON kg_nodes(node_type);
CREATE INDEX IF NOT EXISTS idx_kg_edges_src_rel ON kg_edges(src_id, rel_type);
CREATE INDEX IF NOT EXISTS idx_kg_edges_dst_rel ON kg_edges(dst_id, rel_type);
CREATE INDEX IF NOT EXISTS idx_policies_region_domain_month
    ON policies(primary_region, primary_domain, deadline_month);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_pk INTEGER PRIMARY KEY,
    policy_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    heading TEXT NOT NULL,
    text TEXT NOT NULL,
    embed_provider TEXT NOT NULL,
    embed_dim INTEGER NOT NULL,
    embedding_blob BLOB NOT NULL,
    UNIQUE(policy_id, chunk_id),
    FOREIGN KEY (policy_id) REFERENCES policies(policy_id)
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_policy ON rag_chunks(policy_id);

-- Long-term HITL feedback memory store (v3 Closed-Loop)
CREATE TABLE IF NOT EXISTS agent_memories (
    memory_id INTEGER PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'hitl_feedback',
    domain TEXT,
    target TEXT,
    region TEXT,
    rule_type TEXT NOT NULL,
    pattern TEXT NOT NULL,
    guidance TEXT NOT NULL,
    source_policy_id TEXT,
    hit_count INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_memories_scope
    ON agent_memories(namespace, domain, target, region);

-- Omission-control HITL review queue (v3)
CREATE TABLE IF NOT EXISTS hitl_review_queue (
    queue_id INTEGER PRIMARY KEY,
    policy_id TEXT NOT NULL,
    request_text TEXT,
    reasons_json TEXT NOT NULL,
    number_density REAL,
    missing_caveats_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hitl_queue_status
    ON hitl_review_queue(status, created_at);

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



