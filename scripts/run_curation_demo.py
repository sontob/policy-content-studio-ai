"""Run offline LangGraph Policy Curation Agent demo on 2 real scenarios ($0 cost)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curation_agent import PolicyCurationAgent
from src.memory_store import PolicyMemoryStore


def main() -> None:
    db_path = ROOT / "data" / "policy_kg.db"
    notices_dir = ROOT / "data" / "corpus" / "notices"
    out_path = ROOT / "reports" / "curation_agent_demo.md"

    mem = PolicyMemoryStore(db_path)
    mem.seed_default_hitl_memories()
    agent = PolicyCurationAgent(db_path, notices_dir, memory_store=mem)

    scenarios = [
        ("시나리오 1: 테마별 큐레이션 (2026년 12월 마감 청년 지원사업 비교)", "2026년 12월 마감 청년 지원사업 비교 숏폼과 카드뉴스 기획해 줘"),
        ("시나리오 2: 단건 숏폼·카드뉴스 연계 및 중복주의 점검 (DEV_01)", "DEV_01 공고 숏폼과 카드뉴스 제작 전 유사 사업과 중복지원 주의사항 정리해 줘"),
        ("시나리오 3: HITL 장기메모리 회상 및 괄호 단서 유지 (PBLN_000000000128258)", "PBLN_000000000128258 공고 숏폼과 카드뉴스 제작 전 주의사항 정리해 줘"),
    ]

    lines: list[str] = [
        "# LangGraph 멀티스텝 큐레이션 · 교차검증 Agent 실행 리포트",
        "",
        "- **실행 환경**: 오프라인 결정론적 합성기 (`GroundedDeterministicSynthesizer`, API 비용 `$0`)",
        "- **그래프 흐름**: `route_and_parse` → `gather_kg_sql_tools` → `gather_rag_evidence` → `synthesize_package` → `verify_guardrails` (실패 시 최대 2회 재시도)",
        "",
    ]

    for title, req in scenarios:
        res = agent.run(req)
        draft = res["draft"]
        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- **입력 요청**: `{req}`")
        lines.append(f"- **모드**: `{res['mode']}` | **검증 통과**: `{res['passed']}` (시도 {res['attempt']}회, 위반 {len(res['violations'])}건)")
        lines.append(f"- **선택 공고**: `{draft['selected_policy_ids']}`")
        if draft.get("overlap_notice"):
            lines.append(f"- **중복지원 주의**: {draft['overlap_notice']}")
        lines.append("")
        lines.append("### 숏폼 비교 대본")
        lines.append("")
        lines.append(f"> {draft['shorts_script']}")
        lines.append("")
        lines.append("### 카드뉴스 슬라이드 & 원문 근거")
        lines.append("")
        for slide in draft["card_news_slides"]:
            lines.append(f"- **슬라이드 {slide['slide_no']}. {slide['title']}** (`{slide['source_policy_id']}`)")
            for b in slide["bullets"]:
                lines.append(f"  - {b}")
            lines.append(f"  - 원문 근거: `{slide['evidence_quote']}`")
        lines.append("")
        lines.append("### LangGraph 실행 추적(Trace)")
        lines.append("")
        lines.append(f"```json\n{json.dumps(res['trace'], ensure_ascii=False, indent=2)}\n```")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved demo report: {out_path}")


if __name__ == "__main__":
    main()
