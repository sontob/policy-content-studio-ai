-- Operational SQL analytics queries for PolicyContentStudio Eval & Guardrails

-- Q1. Compare latest runs by mode, model, and prompt version (baseline vs guarded)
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
ORDER BY started_at DESC, mode;

-- Q2. Guardrail violation counts by policy category and rule (JOIN)
SELECT
    rc.category,
    ge.rule,
    COUNT(*) AS event_count
FROM guardrail_events ge
JOIN run_cases rc
  ON rc.run_id = ge.run_id
 AND rc.case_id = ge.case_id
GROUP BY rc.category, ge.rule
ORDER BY event_count DESC, rc.category;

-- Q3. Pipeline stage latency and token cost breakdown (Observability)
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
ORDER BY avg_latency_ms DESC;

-- Q4. Cases blocked on first attempt and recovered by retry loop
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
ORDER BY rc.case_id;

-- Q5. Fact entries with low evidence grounding score (< 0.70)
SELECT
    case_id,
    section_path,
    text,
    matched_chunk_id,
    ROUND(evidence_score, 3) AS evidence_score
FROM fact_entries
WHERE evidence_score IS NULL OR evidence_score < 0.70
ORDER BY evidence_score ASC, case_id;

-- Q6. Human review feedback aggregation (Data Flywheel loop)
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
ORDER BY feedback_count DESC, rc.category;

-- Q7. Policy distribution by primary region and domain (policies aggregation)
SELECT
    COALESCE(primary_region, '미분류') AS primary_region,
    COALESCE(primary_domain, '미분류') AS primary_domain,
    COUNT(*) AS policy_count,
    SUM(has_duplicate_ban) AS duplicate_ban_count,
    SUM(has_self_pay) AS self_pay_count
FROM policies
GROUP BY primary_region, primary_domain
ORDER BY policy_count DESC, primary_region, primary_domain;

-- Q8. Constraint frequency and overlap-risk edge summary (kg_edges + kg_nodes JOIN)
SELECT
    e.rel_type,
    COALESCE(n.label, '정책간_경합') AS constraint_or_pair,
    COUNT(*) AS edge_count
FROM kg_edges e
LEFT JOIN kg_nodes n
  ON n.node_id = e.dst_id
 AND e.rel_type = 'HAS_CONSTRAINT'
WHERE e.rel_type IN ('HAS_CONSTRAINT', 'OVERLAP_RISK')
GROUP BY e.rel_type, constraint_or_pair
ORDER BY e.rel_type, edge_count DESC;

-- Q9. Policy count and max grant summary by deadline month
SELECT
    COALESCE(deadline_month, '상시·미기재') AS deadline_month,
    COUNT(*) AS policy_count,
    MAX(max_amount_krw) AS max_amount_krw,
    ROUND(AVG(CASE WHEN max_amount_krw IS NOT NULL THEN max_amount_krw END), 0) AS avg_amount_krw
FROM policies
GROUP BY deadline_month
ORDER BY deadline_month DESC;

