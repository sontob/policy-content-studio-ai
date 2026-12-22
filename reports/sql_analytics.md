# SQL 운영 분석 · 모니터링 리포트

- **저장소**: SQLite (`cloud-eval/data/eval.db` — PostgreSQL/AWS RDS 호환 스키마)
- **쿼리 출처**: `cloud-eval/sql/analytics.sql`

## Q1. 모드별 무결점 통과율 · 가드레일 통과율 · 비용 비교

| mode | model_id | prompt_version | run_id | case_count | zero_hallucination_pct | guardrail_pass_pct | avg_latency_ms | total_cost_usd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| guarded | bedrock-claude-sonnet-4 | fact-table-v2 | mock_guarded_v1 | 11 | 100.0 | 100.0 | 1550.0 | 0.107 |
| baseline | mock-single-prompt | baseline-v1 | mock_baseline_v1 | 11 | 63.6 | 27.3 | 1030.0 | 0.0495 |

## Q2. 공고 카테고리 × 위반 규칙별 가드레일 차단 건수 (JOIN)

| category | rule | event_count |
| --- | --- | --- |
| 복지·체육 | unstated_number | 6 |
| 주거·청년 | unstated_number | 3 |
| 기업지원 | overclaim | 2 |
| 교육 | unstated_payment_form | 1 |
| 교통 | unstated_payment_form | 1 |

## Q3. 파이프라인 단계(Span)별 평균 지연 시간 · 토큰 · 비용

| stage | span_count | avg_latency_ms | max_latency_ms | total_input_tokens | total_output_tokens | total_cost_usd |
| --- | --- | --- | --- | --- | --- | --- |
| extract_fact_table | 11 | 1260.0 | 1435 | 25520 | 5280 | 0.0935 |
| extract_single | 11 | 1000.0 | 1150 | 19140 | 2860 | 0.0495 |
| retry_extract | 3 | 833.3 | 900 | 7080 | 1260 | 0.0135 |
| parse | 22 | 30.0 | 30 | 0 | 0 | 0.0 |
| retrieve_evidence | 11 | 18.0 | 18 | 0 | 0 | 0.0 |
| guardrail | 14 | 11.6 | 12 | 0 | 0 | 0.0 |

## Q4. 1차 차단 후 재시도(Retry)로 자동 복구된 케이스

| case_id | policy_name | category | attempts | initial_rules |
| --- | --- | --- | --- | --- |
| 01 | 2027년 장애인스포츠강좌이용권 사업 | 복지·체육 | 2 | unstated_number, unstated_number |
| 05 | 2027년 스포츠강좌이용권 사업 | 복지·체육 | 2 | unstated_number, unstated_number |
| 08 | 2026년 하반기 김제시 청년 및 신혼부부 주택 전세자금 대출이자 지원사업 | 주거·청년 | 2 | unstated_number, unstated_number |

## Q5. 원문 근거 매칭 점수 저조 항목 (evidence_score < 0.70)

_조회 결과 없음 (모두 정상 기준 충족)_

## Q6. 사람 검수 피드백 집계 (Data Flywheel)

| category | section_path | reason | feedback_count |
| --- | --- | --- | --- |
| 복지·체육 | benefit.amount | 지급 방식 단서 보완 | 1 |
| 주거·청년 | who.all[0] | 예외 연령 조건 추가 | 1 |
