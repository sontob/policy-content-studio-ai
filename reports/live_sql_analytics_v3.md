# SQL 운영 분석 · 모니터링 리포트

- **저장소**: SQLite (`cloud-eval/data/eval.db` — PostgreSQL/AWS RDS 호환 스키마)
- **쿼리 출처**: `cloud-eval/sql/analytics.sql`

## Q1. 모드별 무결점 통과율 · 가드레일 통과율 · 비용 비교

| mode | model_id | prompt_version | run_id | case_count | zero_hallucination_pct | guardrail_pass_pct | avg_latency_ms | total_cost_usd |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| guarded | apac.amazon.nova-pro-v1:0 | live-fact-table-v3 | live_guarded_v3 | 11 | 90.9 | 72.7 | 23924.8 | 0.2488 |
| guarded | apac.amazon.nova-pro-v1:0 | live-fact-table-v2 | live_guarded_v2 | 11 | 90.9 | 63.6 | 19411.7 | 0.2319 |
| guarded | apac.amazon.nova-pro-v1:0 | live-fact-table-v1 | live_guarded_v1 | 11 | 100.0 | 90.9 | 24588.0 | 0.2923 |
| baseline | apac.amazon.nova-pro-v1:0 | live-baseline-v1 | live_baseline_v1 | 11 | 100.0 | 100.0 | 2504.1 | 0.048 |

## Q2. 공고 카테고리 × 위반 규칙별 가드레일 차단 건수 (JOIN)

| category | rule | event_count |
| --- | --- | --- |
| 주거·청년 | missing_quote | 9 |
| 기업지원 | schema_error | 5 |
| 기업지원 | missing_quote | 4 |
| 교육 | missing_quote | 1 |
| 교육 | schema_error | 1 |
| 교통 | missing_quote | 1 |
| 교통 | schema_error | 1 |
| 기업지원 | unstated_number | 1 |
| 복지·체육 | missing_quote | 1 |
| 복지·체육 | schema_error | 1 |
| 주거·청년 | schema_error | 1 |

## Q3. 파이프라인 단계(Span)별 평균 지연 시간 · 토큰 · 비용

| stage | span_count | avg_latency_ms | max_latency_ms | total_input_tokens | total_output_tokens | total_cost_usd |
| --- | --- | --- | --- | --- | --- | --- |
| extract_fact_table | 33 | 22641.5 | 82381 | 532224 | 108501 | 0.773 |
| extract_single | 11 | 2504.1 | 3569 | 44975 | 3744 | 0.048 |

## Q4. 1차 차단 후 재시도(Retry)로 자동 복구된 케이스

| case_id | policy_name | category | attempts | initial_rules |
| --- | --- | --- | --- | --- |
| 02 | 대안교육기관 및 경기도 외 소재 중·고등학교 입학생 교복비 지원 | 교육 | 3 | schema_error |
| 02 | 대안교육기관 및 경기도 외 소재 중·고등학교 입학생 교복비 지원 | 교육 | 2 | missing_quote |
| 03 | 경기경제자유구역 인력채용 홍보 지원사업 | 기업지원 | 3 | schema_error |
| 03 | 경기경제자유구역 인력채용 홍보 지원사업 | 기업지원 | 2 | schema_error |
| 04 | Age-Tech 종합지원센터 지원사업 컨설팅 참여기업 모집 | 기업지원 | 3 | schema_error |
| 05 | 2027년 스포츠강좌이용권 사업 | 복지·체육 | 2 | schema_error |
| 06 | 2026년 철강산업 전환성장을 위한 사업재편 컨설팅 지원사업 | 기업지원 | 3 | schema_error |
| 06 | 2026년 철강산업 전환성장을 위한 사업재편 컨설팅 지원사업 | 기업지원 | 2 | missing_quote |
| 07 | 2027 미국 바이오 전시회 (BIO USA 2027) 한국관 참가기업 모집 | 기업지원 | 2 | missing_quote |
| 09 | 2026년 서울시 청년월세지원 사업 | 주거·청년 | 3 | missing_quote |
| 09 | 2026년 서울시 청년월세지원 사업 | 주거·청년 | 3 | missing_quote |

## Q5. 원문 근거 매칭 점수 저조 항목 (evidence_score < 0.70)

| case_id | section_path | text | matched_chunk_id | evidence_score |
| --- | --- | --- | --- | --- |
| 10 | apply.deadline | 신청 기간 미정 | C05 | 0.253 |
| 05 | apply.channels[1] | 방문 신청 | C11 | 0.484 |
| 08 | who.all[0] | 관내 거주하는 무주택 청년 및 신혼부부 중 주택 전세자금 대출자 | C05 | 0.545 |
| 08 | apply.documents[2] | 혼인관계증명서 1부 | C18 | 0.554 |
| 05 | notes[0] | 이용 관련 유의사항 | C21 | 0.563 |
| 02 | notes[0] | 지원항목 : 동·하복, 생활복, 체육복 등 ※ 학교에서 교칙 등으로 규정한 단체복(교복) 품목에 한하여 지원 가능 | C06 | 0.594 |
| 05 | exclusions[0] | 국민체육진흥공단 ‘스포츠꿈나무 특기장려금’ | C08 | 0.607 |
| 06 | benefit.points[0] | 기초 컨설팅 지원한도 5,000천원, 심층 컨설팅 지원한도 10,000천원 | C08 | 0.611 |
| 08 | apply.documents[8] | 지방세 세목별(재산세) 과세증명서 ※ 신혼부부의 경우 각 1부 | C18 | 0.644 |

## Q6. 사람 검수 피드백 집계 (Data Flywheel)

_조회 결과 없음 (모두 정상 기준 충족)_
