# AWS 서버리스 배포 및 실전 E2E 검증 증빙

- **최초 배포 일시**: 2026-12-09
- **최소권한 2모델 ARN 실배포 반영**: 2026-12-17 19:01 KST (`2026-12-17T10:01:02Z`, `sam deploy` `UPDATE_COMPLETE`)
- **`GET /results/{job_id}` (`ResultFunction`) 실배포 반영**: 2026-12-23 06:57 KST (`sam deploy` `UPDATE_COMPLETE`)
- **CloudFormation 스택**: `policy-studio-cloud-eval`
- **리전**: `ap-southeast-2` (시드니)
- **배포 모델**: Amazon Bedrock `au.anthropic.claude-haiku-4-5-20251001-v1:0` (기본) + `au.anthropic.claude-sonnet-4-6` (에스컬레이션 상위 모델, IAM 최소권한 2개 ARN만 허용)
  - 참고: `au.anthropic.claude-haiku-5-5` / `global.anthropic.claude-haiku-5-5`는 2026-12-17 실호출 점검 시 계정 권한 제약(`AccessDeniedException: not available for this account`)이 확인되어 기본 모델은 `claude-haiku-4-5-20251001-v1:0`을 유지함.

## 1. 배포된 AWS 리소스 (Infrastructure as Code — `cloud-eval/aws/template.yaml`)

| 리소스 논리 ID | AWS 서비스 | 역할 및 보안 설정 |
| --- | --- | --- |
| `IngestFunction` | AWS Lambda + HTTP API | `POST /analyze` 요청 검증, SHA-256 해시 생성, S3 원문 저장 및 SQS 발행 |
| `WorkerFunction` | AWS Lambda (SQS 트리거) | S3 원문 로드 → Bedrock 구조화 추출 → 가드레일 검증/Retry → 근거 매칭 → S3 결과 저장 |
| `ResultFunction` | AWS Lambda + HTTP API | `GET /results/{job_id}` S3 결과 조회 (완료 시 `200`, 처리 중 `202`, 형식 오류 `400` 반환) |
| `PolicyNoticeBucket` | Amazon S3 | `PublicAccessBlockConfiguration`(4개 전체 차단) + `AES256` 서버 측 암호화 |
| `AnalysisQueue` / `AnalysisDeadLetterQueue` | Amazon SQS | 비동기 큐 + 3회 실패 시 DLQ 격리 |
| `ExternalApiSecrets` | AWS Secrets Manager | 외부 API 키 중앙 암호화 관리 |
| `WorkerErrorAlarm` | Amazon CloudWatch | Worker Lambda 오류 발생 시 즉시 알람 트리거 |

- **API Endpoint**: `https://ydnd8mvaf6.execute-api.ap-southeast-2.amazonaws.com/analyze`
- **Result Endpoint**: `https://ydnd8mvaf6.execute-api.ap-southeast-2.amazonaws.com/results/{job_id}`
- **S3 Bucket**: `policy-studio-cloud-eval-policynoticebucket-082kuzft9jjg`

## 2. 실전 E2E 호출 검증 결과 (`10_kpass-notice.txt`)

1. **요청 (`POST /analyze`)**: `202 Accepted` 반환
   - `job_id`: `fd9251e3e4a9`
   - `content_hash`: `fd9251e3e4a981ebe3bae929f3011358c54e4f8200e662b5ec7289a93f72c73d`
2. **비동기 처리 결과 (`s3://.../results/fd9251e3e4a9.json`)**:
   - **가드레일 통과 여부**: `passed: true` (`violations: []`)
   - **시도 횟수**: `1회`
   - **토큰 사용량**: 입력 `5,022` / 출력 `1,240`
   - **추출 및 근거 매칭**: `who` · `benefit.tiers`(일반 20%, 청년 30%, 저소득층 53.3%) · `benefit.points`(월 최대 60회 한도) · `payment` · `exclusions` · `apply.channels` · `notes` 등 총 **14개 구조화 항목** 모두 원문 청크(`C01`~`C02`) 매칭 완료.

## 3. `GET /results/{job_id}` 실서버 호출 검증 (2026-12-23)

1. **완료 결과 조회 (`GET /results/fd9251e3e4a9`)**: `200 OK`
   - `status: "completed"`, `passed: true`, `fact_table` 정상 반환 확인.
2. **대기 중 조회 (`GET /results/000000000000`)**: `202 Accepted`
   - `job_id: "000000000000"`, `status: "pending"` 반환 확인.
3. **잘못된 ID 형식 (`GET /results/invalid`)**: `400 Bad Request`
   - `error: "Invalid job_id format"` 반환 확인.
