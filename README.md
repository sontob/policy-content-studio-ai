# Policy Content Studio — AI · Data Engineering Backend (`cloud-eval/`)

공공 정책 공고를 지식그래프(KG)·하이브리드 RAG·LangGraph Multi-Step Agent·결정론적 가드레일로 구조화하고 검증하는 AI·데이터 백엔드입니다.  
Electron 기반 데스크톱 앱(**Policy Content Studio v1**, 팀/상용 자산으로 비공개)과 FastAPI·AWS SAM 서버리스 백엔드로 통합 연동됩니다.

---

## 1. 기술 스택

- **Python**: `LangGraph`, `Pydantic`, `NetworkX`, `NumPy`, `pytest`
- **AWS**: `SAM` (API Gateway, Lambda, SQS, S3) / `Bedrock` (Claude Haiku 4.5, Sonnet 4.6, Titan Embed v2)
- **SQL**: `SQLite`

---

## 2. 핵심 아키텍처 및 6대 모듈

```text
[공공 무인증 커넥터 3종 + v1 Electron 앱 (시군구 2단계 필터 · 로컬 Remotion 0원 렌더)]
   │ FastAPI (api/server.py) / AWS SAM (POST /analyze · GET /results/{job_id})
   ▼
[AWS SAM 서버리스 파이프라인 (aws/handlers.py · template.yaml)]
   ├─ API Gateway + IngestFunction ──▶ S3 (raw/<sha256>.txt) + SQS/DLQ
   └─ WorkerFunction (Haiku 4.5 기본 · 2회 실패 시 Sonnet 4.6 에스컬레이션)
         │
         ▼
[KG · Hybrid RAG (src/kg_store.py · src/vector_rag.py)]
   ├─ 111편 공고 온톨로지 (193노드 · 1,346엣지 · 중복경합 OVERLAP_RISK 13쌍)
   └─ KG/SQL 사전 필터 + Vector/BM25 RRF + 2단계 Reranker (580청크)
         │
         ▼
[LangGraph 5단계 Agent + 결정론적 Guardrails (src/curation_agent.py · src/guardrails.py)]
   └─ 한글 금액 정규화 · 원문 숫자/한정어 대조 → 통과 문서 가짜 숫자 유출 0.0%
         │
         ▼
[암묵적 HITL · 장기메모리 (src/memory_store.py)]
   └─ 제작 단계(Step 1·2·4·6·7·8) 수정·반려 diff 자동 분석 → 유사 공고 생성 시 재조회
```

### 주요 디렉터리
- `src/`: 6대 핵심 모듈(`guardrails.py`, `kg_store.py`, `vector_rag.py`, `curation_agent.py`, `memory_store.py`) 및 무인증 공공 커넥터(`connectors.py`), 자율 수집(`inbox_pipeline.py`), 2단계 지역 필터(`korea_regions.py`), 평가기(`corpus_eval.py`, `tier2_eval.py`)
- `aws/`: SAM IaC 템플릿(`template.yaml`), Lambda 핸들러(`handlers.py`: `ingest_handler`, `worker_handler`, `result_handler`), Linux x86_64 패키징(`build_package.py`)
- `api/`: v1 Electron 앱 연동용 FastAPI 통합 서버(`server.py`)
- `sql/`: SQLite 스키마(`schema.sql`) 및 분석 쿼리(`analytics.sql`)
- `scripts/`: 10,000건 부하 스트레스 벤치마크(`benchmark_scale_10k.py`), 평가·빌드 스크립트
- `reports/`: AWS 실서버 E2E 증빙, Tier 1/2 정량 평가, 4단계 Ablation, 10k 부하 실측 리포트
- `portfolio/`: 2페이지 A4 포트폴리오 HTML/PDF 및 빌드 스크립트(`build_pdf.py`)

---

## 3. AWS SAM 실서버 배포 및 E2E 검증 (`ap-southeast-2`)

- **CloudFormation 스택**: `policy-studio-cloud-eval` (`aws/template.yaml`)
- **최소권한 IAM**: `au.anthropic.claude-haiku-4-5-20251001-v1:0` (기본) + `au.anthropic.claude-sonnet-4-6` (에스컬레이션) 2개 모델 ARN만 허용
- **실서버 검증 (`reports/aws_deploy_evidence.md`)**:
  - `POST /analyze` (`10_kpass-notice.txt`): `202 Accepted` → Job `fd9251e3e4a9` 1회 통과(`passed: true`, 입력 `5,022` / 출력 `1,240` 토큰, 14개 항목 원문 매칭)
  - `GET /results/{job_id}`: 완료(`fd9251e3e4a9`) **`200 OK`**, 대기(`000000000000`) **`202 Accepted`**, 잘못된 ID(`invalid`) **`400 Bad Request`** 확인

---

## 4. 정량 검증 결과

### ① 단건 추출·가드레일 검증 — 111편 Bedrock (`Nova Pro`, 총 $0.92)

| 단계 | 편수 | 자동 통과율 | 통과 문서 숫자 유출 | 재시도 복구율 | P95 지연 | 판정 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pilot_v1` | 30 | 86.7% | 0.0% | 42.9% | 17.83 s | FAIL |
| `pilot_v2` | 30 | 93.3% | 0.0% | 60.0% | 14.24 s | PASS |
| `Dev full` | 81 | 96.3% | 0.0% | 75.0% | 16.59 s | PASS |
| **`Holdout`** | **30** | **96.7%** | **0.0%** | **75.0%** | **11.08 s** | **PASS** |

- Holdout 평균 `7.25s` · 건당 `$0.0071`. Tier 2(12편) 핵심 숫자 재현율 **84.7%**, 가짜 숫자 0건.

### ② 다문서 큐레이션 4단계 Ablation — 자체 25문항 (`Titan Embed v2`, 512d)

| 단계 | Recall@4 | 조건 필터 Precision | Overlap 탐지 | 평균 Latency |
| --- | :---: | :---: | :---: | :---: |
| ① Vector Only | 51.0% | 25.0% | 0.0% | 8.27 ms |
| ② + BM25 (RRF) | 51.3% | 25.0% | 0.0% | 8.17 ms |
| ③ + KG/SQL 사전 필터 | 92.0% | 100.0% | 100.0% | 7.01 ms |
| **④ + 2단계 Reranker** | **94.0%** | **100.0%** | **100.0%** | **7.72 ms** |

- Full Ours 생성 품질: Faithfulness **98.0%** · 가드레일 통과 **96.0%** · 통과 출력 숫자 유출 **0.0%**.

### ③ 대량 데이터 병목 스트레스 실측 — 10,000건 (50,000청크, 512d `float32`)

![10k Stress Benchmark](reports/charts/stress_benchmark_10k.png)

- **SQLite 복합 인덱스(P95)**: 3조건 메타 필터 `2.89 → 0.11 ms` (**27.3x**), KG 2-hop 교집합 `16.92 → 3.44 ms` (**4.9x**).
- **사전 필터 & 메모리**: 복합 3조건 필터(선택도 `0.06%`) P95 `0.12 ms` (`17,464 TPS`), 온디맨드 DB 로드 피크 메모리 `0.72 MB` (전수 상주 `97.66 MB` 대비 135배 절감).
- **병목 확인**: 단일 조건(선택도 `6.00%`)은 NumPy 팬시 인덱싱 복사 비용으로 P95 `8.51 ms`가 되어 전수 스캔(`3.39 ms`)보다 느려지는 역전 구간을 실측함.

---

## 5. 실행 및 테스트 재현

```powershell
# 1. 전체 단위·통합 테스트 실행 (70 passed)
.\.venv\Scripts\python.exe -m pytest -q

# 2. 10,000건(50,000청크) 스트레스 벤치마크 재실행
.\.venv\Scripts\python.exe scripts\benchmark_scale_10k.py

# 3. v1 Electron 앱 연동용 FastAPI 로컬 서버 실행
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8765
```

---

## 6. 현재 한계 및 확장 과제

- **벡터 저장소 스케일아웃**: 50,000청크 초과 대규모 코퍼스에서는 단일 조건 팬시 인덱싱 병목 및 상주 메모리(`97.66 MB`) 해소를 위해 **PostgreSQL + pgvector(HNSW)** 전환이 필요합니다.
- **클라우드 전면 이관(Phase B)**: 핵심 분석 파이프라인(`/analyze`, `/results/{job_id}`)은 AWS SAM 실서버에서 동작하며, v1 제작 단계(Step 2~4 외부 LLM·TTS·이미지 호출)의 서버리스 프록시 이관 및 CI/CD 자동화는 차기 과제입니다.
