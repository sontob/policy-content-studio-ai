# 25문항 다문서 큐레이션 정량 비교 리포트 (Retrieval · Generation 분리 평가)

- **평가 문항**: 총 25문항 (조건 필터 10 · 의미 검색 8 · 단건 연계/중복주의 7)
- **대상 코퍼스**: 실제 정책 공고 111편 (`data/corpus/`, 580청크)
- **기본 임베딩**: `local-ko-hash-384` (오프라인 `$0`)

## 1. Retrieval vs Generation 분리 평가 (로컬 임베딩 기준)

| 구분 | 평가 지표 | Baseline (단순 Vector RAG) | Ours (KG+SQL+RAG+Rerank+Agent) | 격차 |
| --- | --- | ---: | ---: | ---: |
| **Retrieval** | 공고 선별 재현율 (Context Recall@4) | 42.0% | **94.0%** | +52.0%p |
| **Retrieval** | 조건 필터 정밀도 (Context Precision) | 15.0% | **100.0%** | +85.0%p |
| **Retrieval** | 중복지원 경합 탐지율 (Overlap Risk) | 0.0% | **100.0%** | +100.0%p |
| **Generation** | 근거 충실도 (Faithfulness) | 88.0% | **98.0%** | +10.0%p |
| **Generation** | 가드레일 통과율 | 76.0% | **96.0%** | +20.0%p |
| **Generation** | 통과 출력물 숫자 환각 유출률 | 0.0% | **0.0%** | +0.0%p |
| **System** | 평균 응답 지연 | 65.3 ms | 97.3 ms | +32.0 ms |

## 2. 로컬 임베딩 vs AWS Bedrock Titan Embed v2 (`amazon.titan-embed-text-v2:0`, 512d) 실측 비교

| 평가 지표 | Local Baseline | Local Ours | Titan v2 Baseline | Titan v2 Ours |
| --- | ---: | ---: | ---: | ---: |
| Context Recall@4 | 42.0% | **94.0%** | 51.0% | **94.0%** |
| Context Precision (필터) | 15.0% | **100.0%** | 25.0% | **100.0%** |
| Overlap Risk 탐지율 | 0.0% | **100.0%** | 0.0% | **100.0%** |
| Faithfulness (근거 충실도) | 88.0% | **98.0%** | 92.0% | **98.0%** |
| 가드레일 통과율 | 76.0% | **96.0%** | 84.0% | **96.0%** |
| 통과 숫자 환각 유출률 | 0.0% | **0.0%** | 0.0% | **0.0%** |

## 3. 4단계 누적 Ablation Study (`bedrock:amazon.titan-embed-text-v2:0:512`, 25문항 실측)

| 단계 | Context Recall@4 | 조건 필터 Precision | Overlap 탐지율 | 평균 검색 Latency (ms) |
| --- | ---: | ---: | ---: | ---: |
| ① Vector Only (Titan v2) | 51.0% | 25.0% | 0.0% | 8.27 ms |
| ② + BM25 Hybrid (RRF) | 51.3% | 25.0% | 0.0% | 8.17 ms |
| ③ + KG/SQL 사전 필터 | 92.0% | 100.0% | 100.0% | 7.01 ms |
| ④ + 2단계 Reranker (Full Ours) | 94.0% | 100.0% | 100.0% | 7.72 ms |

## 4. 유형별 세부 비교 (Recall@4 / Filter Precision)

| 문항 유형 | Baseline Recall@4 | Hybrid Recall@4 | Baseline 필터 정밀도 | Hybrid 필터 정밀도 |
| --- | ---: | ---: | ---: | ---: |
| 조건 필터 큐레이션 (10문항) | 28.3% | **95.0%** | 15.0% | **100.0%** |
| 일상어 의미 검색 (8문항) | 95.8% | **87.5%** | 100.0% | **100.0%** |
| 단건 연계·중복주의 (7문항) | 0.0% | **100.0%** | 100.0% | **100.0%** |
