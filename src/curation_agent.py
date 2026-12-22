"""LangGraph multi-step Policy Curation & Cross-Verification Agent (v3)."""

from __future__ import annotations

import inspect
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional, Protocol, TypedDict

from pydantic import BaseModel, Field, ValidationError

try:
    from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]

    GRAPH_BACKEND = "langgraph"
except ImportError:  # e.g. Windows Smart App Control blocking unsigned ormsgpack.pyd
    END = "__end__"
    GRAPH_BACKEND = "pure-python-stategraph"

    class _CompiledStateGraph:
        def __init__(
            self,
            entry: str,
            nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
            edges: dict[str, str],
            cond_edges: dict[str, tuple[Callable[[dict[str, Any]], str], dict[str, str]]],
        ) -> None:
            self._entry = entry
            self._nodes = nodes
            self._edges = edges
            self._cond_edges = cond_edges

        def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
            state = dict(initial_state)
            current = self._entry
            for _ in range(30):
                if current == END:
                    return state
                updates = self._nodes[current](state)
                if updates:
                    state.update(updates)
                if current in self._cond_edges:
                    router, mapping = self._cond_edges[current]
                    current = mapping[router(state)]
                elif current in self._edges:
                    current = self._edges[current]
                else:
                    return state
            raise RuntimeError("StateGraph exceeded maximum step limit (30)")

    class StateGraph:  # type: ignore[no-redef]
        def __init__(self, _state_schema: Any) -> None:
            self._entry: str = ""
            self._nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
            self._edges: dict[str, str] = {}
            self._cond_edges: dict[
                str, tuple[Callable[[dict[str, Any]], str], dict[str, str]]
            ] = {}

        def set_entry_point(self, name: str) -> None:
            self._entry = name

        def add_node(self, name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
            self._nodes[name] = fn

        def add_edge(self, src: str, dst: str) -> None:
            self._edges[src] = dst

        def add_conditional_edges(
            self,
            src: str,
            router: Callable[[dict[str, Any]], str],
            mapping: dict[str, str],
        ) -> None:
            self._cond_edges[src] = (router, mapping)

        def compile(self) -> _CompiledStateGraph:
            return _CompiledStateGraph(
                self._entry,
                self._nodes,
                self._edges,
                self._cond_edges,
            )

from .bedrock_client import DEFAULT_ESCALATION_MODEL_ID, _extract_json_object
from .db import EvalDatabase, SpanRecord
from .guardrails import (
    OVERCLAIM_PATTERNS,
    Violation,
    evaluate_hitl_routing,
    extract_number_values,
    find_unstated_payment_forms,
    quote_in_notice,
)
from .kg_store import PolicyKnowledgeGraph
from .memory_store import PolicyMemoryStore
from .vector_rag import HybridPolicyRAG

_POLICY_ID_RE = re.compile(r"\b(DEV_\d+|PBLN_\d+)\b")
_MONTH_RE = re.compile(r"(20\d{2})\s*년\s*(\d{1,2})\s*월|(\d{1,2})\s*월\s*마감")

_REGION_FILTER_WORDS = (
    "서울",
    "부산",
    "대구",
    "인천",
    "광주",
    "대전",
    "울산",
    "세종",
    "경기",
    "강원",
    "충북",
    "충남",
    "전북",
    "전남",
    "경북",
    "경남",
    "제주",
    "전국",
)
_TARGET_FILTER_WORDS = (
    ("청년", ("청년",)),
    ("중소기업", ("중소기업", "벤처기업")),
    ("소상공인", ("소상공인", "자영업자")),
    ("창업·예비창업", ("창업", "스타트업")),
    ("장애인", ("장애인",)),
    ("신혼부부", ("신혼부부",)),
    ("농·어업인", ("어업인", "농업인", "어촌")),
    ("아동·청소년·학생", ("아동", "청소년", "학생")),
    ("구직자·미취업", ("구직자", "미취업")),
)
_DOMAIN_FILTER_WORDS = (
    ("주거", ("주거", "월세", "전세", "임차료")),
    ("복지·체육", ("스포츠", "체육", "강좌", "복지")),
    ("교육", ("교육", "교복", "장학")),
    ("창업·사업화", ("창업", "사업화", "시제품")),
    ("금융·자금", ("융자", "보증", "지원금", "자금")),
    ("수출·해외진출", ("수출", "해외", "전시회", "박람회")),
    ("R&D·기술", ("r&d", "연구개발", "기술개발", "실증")),
    ("인력·채용", ("채용", "인력", "고용")),
    ("교통", ("교통", "k-패스", "대중교통")),
    ("농림·수산", ("어촌", "어업", "농업", "수산")),
)


class CardSlide(BaseModel):
    slide_no: int
    title: str = Field(..., min_length=1, max_length=120)
    bullets: list[str] = Field(..., min_length=1)
    source_policy_id: str
    evidence_quote: str = Field(..., min_length=2)


class CurationPackage(BaseModel):
    mode: Literal["curation", "single_related"]
    theme_title: str = Field(..., min_length=1, max_length=160)
    selected_policy_ids: list[str] = Field(..., min_length=1)
    shorts_script: str = Field(..., min_length=10)
    card_news_slides: list[CardSlide] = Field(..., min_length=1)
    overlap_notice: Optional[str] = None
    citations: list[dict[str, str]] = Field(default_factory=list)


class CurationSynthesizer(Protocol):
    def synthesize(
        self,
        *,
        request: str,
        mode: Literal["curation", "single_related"],
        candidates: list[dict[str, Any]],
        overlap_warnings: list[dict[str, Any]],
        rag_evidence: list[dict[str, Any]],
        previous_violations: list[dict[str, Any]],
        memory_rules: Optional[list[dict[str, Any]]] = None,
        model_id: Optional[str] = None,
    ) -> CurationPackage: ...


def verify_curation_package(
    pkg: CurationPackage,
    notice_texts: dict[str, str],
    *,
    has_constraints: bool = True,
    memory_rules: Optional[list[dict[str, Any]]] = None,
) -> list[Violation]:
    """Verify multi-policy script, card slides, numbers, quotes, and overclaims."""
    violations: list[Violation] = []
    if not notice_texts:
        return [
            Violation(
                path="$",
                rule="schema_error",
                detail="검증할 원문 공고 텍스트가 비어 있습니다.",
            )
        ]

    allowed_numbers: set[float] = set()
    for txt in notice_texts.values():
        allowed_numbers |= extract_number_values(txt)
    concat_notices = "\n".join(notice_texts.values())

    script_nums = extract_number_values(pkg.shorts_script)
    bad_script_nums = sorted(n for n in script_nums if n not in allowed_numbers)
    if bad_script_nums:
        formatted = ", ".join(
            str(int(n)) if n.is_integer() else str(n) for n in bad_script_nums
        )
        violations.append(
            Violation(
                path="shorts_script",
                rule="unstated_number",
                detail=f"대본에 선택된 공고문 원문에 없는 숫자가 포함되었습니다: {formatted}",
            )
        )

    bad_script_forms = find_unstated_payment_forms(pkg.shorts_script, concat_notices)
    if bad_script_forms:
        violations.append(
            Violation(
                path="shorts_script",
                rule="unstated_payment_form",
                detail=f"대본에 원문에 없는 지급 형태어가 포함되었습니다: {', '.join(bad_script_forms)}",
            )
        )

    if has_constraints:
        compact_script = re.sub(r"\s+", " ", pkg.shorts_script)
        for phrase in OVERCLAIM_PATTERNS:
            if phrase in compact_script:
                violations.append(
                    Violation(
                        path="shorts_script",
                        rule="overclaim",
                        detail=f"제한 조건이 있는 공고인데 과장 표현을 사용했습니다: '{phrase}'",
                    )
                )

    for idx, slide in enumerate(pkg.card_news_slides):
        src_pid = slide.source_policy_id
        src_text = notice_texts.get(src_pid)
        if src_text is None:
            violations.append(
                Violation(
                    path=f"card_news_slides[{idx}].source_policy_id",
                    rule="missing_quote",
                    detail=f"존재하지 않는 공고 ID를 참조했습니다: '{src_pid}'",
                )
            )
            continue

        if not quote_in_notice(slide.evidence_quote, src_text):
            violations.append(
                Violation(
                    path=f"card_news_slides[{idx}].evidence_quote",
                    rule="missing_quote",
                    detail=f"카드뉴스 근거 인용문이 원문({src_pid})에 없습니다: '{slide.evidence_quote}'",
                )
            )

        slide_body = f"{slide.title} " + " ".join(slide.bullets)
        slide_nums = extract_number_values(slide_body)
        bad_slide_nums = sorted(n for n in slide_nums if n not in allowed_numbers)
        if bad_slide_nums:
            formatted = ", ".join(
                str(int(n)) if n.is_integer() else str(n) for n in bad_slide_nums
            )
            violations.append(
                Violation(
                    path=f"card_news_slides[{idx}]",
                    rule="unstated_number",
                    detail=f"카드뉴스에 원문에 없는 숫자가 포함되었습니다: {formatted}",
                )
            )

        bad_forms = find_unstated_payment_forms(slide_body, src_text)
        if bad_forms:
            violations.append(
                Violation(
                    path=f"card_news_slides[{idx}]",
                    rule="unstated_payment_form",
                    detail=f"카드뉴스에 원문({src_pid})에 없는 지급 형태어가 포함되었습니다: {', '.join(bad_forms)}",
                )
            )

    for rule in memory_rules or []:
        rtype = rule.get("rule_type")
        pattern = str(rule.get("pattern") or "").strip()
        if not pattern:
            continue
        if rtype in ("parenthetical_caveat", "required_clause"):
            for pid, txt in notice_texts.items():
                if pattern not in txt:
                    continue
                slide_texts = " ".join(
                    f"{s.title} {' '.join(s.bullets)} {s.evidence_quote}"
                    for s in pkg.card_news_slides
                    if s.source_policy_id == pid
                )
                if pattern not in pkg.shorts_script and pattern not in slide_texts:
                    violations.append(
                        Violation(
                            path=f"memory_rule:{pid}",
                            rule="missing_quote",
                            detail=f"[HITL 장기메모리] 원문 필수 단서 '{pattern}' 누락",
                        )
                    )
        elif rtype == "forbidden_pattern":
            all_out = pkg.shorts_script + " " + " ".join(
                f"{s.title} {' '.join(s.bullets)}" for s in pkg.card_news_slides
            )
            if pattern in all_out:
                violations.append(
                    Violation(
                        path="memory_rule:forbidden",
                        rule="overclaim",
                        detail=f"[HITL 장기메모리] 금칙 표현 '{pattern}' 포함",
                    )
                )

    return violations


class GroundedDeterministicSynthesizer:
    """Zero-cost synthesizer assembling verified scripts & slides from KG + RAG evidence."""

    def synthesize(
        self,
        *,
        request: str,
        mode: Literal["curation", "single_related"],
        candidates: list[dict[str, Any]],
        overlap_warnings: list[dict[str, Any]],
        rag_evidence: list[dict[str, Any]],
        previous_violations: list[dict[str, Any]],
        memory_rules: Optional[list[dict[str, Any]]] = None,
        model_id: Optional[str] = None,
    ) -> CurationPackage:
        ev_by_pid: dict[str, dict[str, Any]] = {}
        for ev in rag_evidence:
            pid = ev["policy_id"]
            if pid not in ev_by_pid:
                ev_by_pid[pid] = ev

        has_num_retry = any(v.get("rule") == "unstated_number" for v in previous_violations)
        flagged_nums: set[str] = set()
        if has_num_retry:
            for v in previous_violations:
                if v.get("rule") == "unstated_number":
                    detail = str(v.get("detail", ""))
                    if ":" in detail:
                        for part in detail.split(":")[-1].split(","):
                            tok = part.strip()
                            if tok:
                                flagged_nums.add(tok)

        selected = candidates[:4]
        selected_ids = [c["policy_id"] for c in selected]

        script_lines: list[str] = []
        slides: list[CardSlide] = []
        citations: list[dict[str, str]] = []

        if mode == "single_related" and selected:
            main = selected[0]
            main_title = re.sub(r"\(\d{1,2}\.\d{1,2}마감\)", "", main["title"]).strip()
            if has_num_retry:
                main_title = re.sub(r"\d+(?:\.\d+)?", "", main_title).strip()
            script_lines.append(
                f"이번 공고인 {main_title} 안내와 함께 꼭 확인해야 할 연계·주의 사항을 정리합니다."
            )
        else:
            script_lines.append(
                "요청하신 주제에 맞는 핵심 지원사업을 원문 근거 중심으로 비교해 드립니다."
            )

        for idx, cand in enumerate(selected, start=1):
            pid = cand["policy_id"]
            title = re.sub(r"\(\d{1,2}\.\d{1,2}마감\)", "", cand["title"]).strip()
            if has_num_retry:
                title = re.sub(r"\d+(?:\.\d+)?", "", title).strip()
            region = cand.get("primary_region") or "전국"
            domain = cand.get("primary_domain") or "지원사업"
            deadline = "공고문 확인" if has_num_retry else (cand.get("deadline_end") or "공고문 확인")
            constraints = cand.get("constraints") or []
            ev = ev_by_pid.get(pid)
            raw_chunk = (ev or {}).get("text") or ""
            quote = self._pick_verbatim_line(raw_chunk, title)

            amt = None if has_num_retry else cand.get("max_amount_krw")
            amt_str = f"최대 {amt:,}원" if amt else "세부 금액은 공고문 참고"
            constraint_str = ", ".join(constraints) if constraints else "공고문 요건 확인"

            if mode == "single_related" and idx > 1:
                role_prefix = "연계·비교 사업"
            else:
                role_prefix = "핵심 사업"

            script_lines.append(
                f"{role_prefix} {title}({region}, {domain})은 {amt_str} 규모이며 마감일은 {deadline}입니다."
            )
            bullets = [
                f"지역·분야: {region} · {domain}",
                f"지원 규모·마감: {amt_str} / {deadline}",
                f"주요 요건: {constraint_str}",
            ]
            for pat in cand.get("matched_memory_patterns", []):
                if pat not in " ".join(bullets) and pat not in quote:
                    bullets.append(f"필수 단서 확인: {pat}")
            slides.append(
                CardSlide(
                    slide_no=idx,
                    title=f"{title[:45]}",
                    bullets=bullets,
                    source_policy_id=pid,
                    evidence_quote=quote,
                )
            )
            citations.append(
                {
                    "policy_id": pid,
                    "title": title,
                    "chunk_id": (ev or {}).get("chunk_id") or "C01",
                    "evidence_quote": quote,
                }
            )

        overlap_notice: Optional[str] = None
        if overlap_warnings:
            first_warn = overlap_warnings[0]
            warn_title = re.sub(r"\(\d{1,2}\.\d{1,2}마감\)", "", str(first_warn.get("title", ""))).strip()
            overlap_notice = (
                f"중복지원 주의: {warn_title} 등과 대상·분야가 겹치므로 "
                "신청 전 중복 수혜 제한 여부를 반드시 확인하세요."
            )
            script_lines.append(overlap_notice)
        else:
            script_lines.append("신청 전 거주지·연령·자부담 단서 조건을 검수 시트에서 다시 확인하세요.")

        theme_title = (
            f"{selected[0]['title']} 연관·중복주의 점검"
            if mode == "single_related" and selected
            else f"테마 큐레이션: {request[:50]}"
        )

        return CurationPackage(
            mode=mode,
            theme_title=theme_title,
            selected_policy_ids=selected_ids,
            shorts_script=" ".join(script_lines),
            card_news_slides=slides,
            overlap_notice=overlap_notice,
            citations=citations,
        )

    @staticmethod
    def _pick_verbatim_line(chunk_text: str, fallback_title: str) -> str:
        for line in chunk_text.splitlines():
            cleaned = line.strip()
            if len(cleaned) >= 8:
                return cleaned[:100]
        if chunk_text.strip():
            return chunk_text.strip()[:100]
        return fallback_title[:40]


class BedrockCurationSynthesizer:
    """Amazon Bedrock Converse API synthesizer for live multi-policy generation."""

    def __init__(
        self,
        model_id: str = "apac.amazon.nova-pro-v1:0",
        region_name: str = "ap-southeast-2",
        client: Any = None,
    ) -> None:
        self.model_id = model_id
        self.region_name = region_name
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import boto3  # type: ignore[import-not-found]

        self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def synthesize(
        self,
        *,
        request: str,
        mode: Literal["curation", "single_related"],
        candidates: list[dict[str, Any]],
        overlap_warnings: list[dict[str, Any]],
        rag_evidence: list[dict[str, Any]],
        previous_violations: list[dict[str, Any]],
        memory_rules: Optional[list[dict[str, Any]]] = None,
        model_id: Optional[str] = None,
    ) -> CurationPackage:
        schema_json = json.dumps(CurationPackage.model_json_schema(), ensure_ascii=False)
        prompt_parts = [
            "당신은 정책 숏폼·카드뉴스 큐레이션 기획 AI입니다.",
            "반드시 아래 제공된 공고 후보와 원문 근거 청크만을 사용해 JSON을 생성하세요.",
            "규칙: (1) 원문에 없는 숫자·금액·기한 금지, (2) 각 카드뉴스 슬라이드의 evidence_quote는 원문 청크에 실제 존재하는 연속 구절 그대로 복사, (3) 제한 조건이 있으면 '누구나/조건 없이/무조건' 표현 금지.",
            f"요청: {request}",
            f"모드: {mode}",
            f"후보 공고: {json.dumps(candidates, ensure_ascii=False)}",
            f"중복지원 경고: {json.dumps(overlap_warnings, ensure_ascii=False)}",
            f"과거 HITL 장기메모리 규칙: {json.dumps(memory_rules or [], ensure_ascii=False)}",
            f"원문 근거 청크: {json.dumps(rag_evidence, ensure_ascii=False)}",
            f"출력 JSON Schema: {schema_json}",
        ]
        if previous_violations:
            prompt_parts.append(
                "직전 검증 실패 사유(반드시 수정):\n"
                + json.dumps(previous_violations, ensure_ascii=False)
            )
        prompt = "\n\n".join(prompt_parts)

        client = self._get_client()
        resp = client.converse(
            modelId=model_id or self.model_id,
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"temperature": 0.0, "maxTokens": 3000},
        )
        blocks = resp["output"]["message"]["content"]
        raw = "".join(b.get("text", "") for b in blocks if isinstance(b, dict))
        cleaned = _extract_json_object(raw)
        try:
            return CurationPackage.model_validate_json(cleaned)
        except ValidationError as exc:
            raise ValueError(f"Bedrock CurationPackage 파싱 실패: {exc}") from exc


class CurationState(TypedDict):
    request: str
    mode: Literal["curation", "single_related"]
    query_scope: Literal["global", "local"]
    target_policy_id: Optional[str]
    filters: dict[str, Any]
    candidate_policies: list[dict[str, Any]]
    overlap_warnings: list[dict[str, Any]]
    memory_rules: list[dict[str, Any]]
    rag_evidence: list[dict[str, Any]]
    draft: Optional[dict[str, Any]]
    violations: list[dict[str, Any]]
    attempt: int
    max_retries: int
    passed: bool
    needs_hitl_review: bool
    hitl_reasons: list[str]
    escalated: bool
    model_used: str
    trace: list[dict[str, Any]]


class PolicyCurationAgent:
    """LangGraph 5-node multi-step agent: Route -> KG/SQL -> RAG -> Synthesize -> Guardrail."""

    def __init__(
        self,
        db_path: Path,
        notices_dir: Path,
        *,
        kg: Optional[PolicyKnowledgeGraph] = None,
        rag: Optional[HybridPolicyRAG] = None,
        synthesizer: Optional[CurationSynthesizer] = None,
        memory_store: Optional[PolicyMemoryStore] = None,
        escalation_synthesizer: Optional[CurationSynthesizer] = None,
        escalation_model_id: Optional[str] = None,
    ) -> None:
        self.db_path = db_path
        self.notices_dir = notices_dir
        self.kg = kg or PolicyKnowledgeGraph(db_path)
        self.rag = rag or HybridPolicyRAG(db_path)
        self.synthesizer: CurationSynthesizer = (
            synthesizer or GroundedDeterministicSynthesizer()
        )
        self.memory_store = memory_store or PolicyMemoryStore(db_path)
        self.escalation_synthesizer = escalation_synthesizer
        self.escalation_model_id: str = (
            os.getenv("BEDROCK_ESCALATION_MODEL_ID", DEFAULT_ESCALATION_MODEL_ID)
            if escalation_model_id is None
            else escalation_model_id
        )
        self._manifest_filenames = self._load_manifest_filenames()
        self._graph = self._compile_graph()

    def _load_manifest_filenames(self) -> dict[str, str]:
        manifest_path = self.notices_dir.parent / "all_manifest.json"
        if not manifest_path.exists():
            return {}
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {str(m["id"]): str(m["filename"]) for m in data}

    def _load_notice_text(self, policy_id: str) -> Optional[str]:
        fname = self._manifest_filenames.get(policy_id, f"{policy_id}.txt")
        path = self.notices_dir / fname
        if path.exists():
            return path.read_text(encoding="utf-8")
        return None

    @staticmethod
    def _parse_filters(request: str) -> dict[str, Any]:
        filters: dict[str, Any] = {}
        for region in _REGION_FILTER_WORDS:
            if region in request:
                filters["region"] = region
                break
        for label, keywords in _TARGET_FILTER_WORDS:
            if any(kw in request for kw in keywords):
                filters["target"] = label
                break
        lowered = request.lower()
        for label, keywords in _DOMAIN_FILTER_WORDS:
            if any(kw in lowered for kw in keywords):
                filters["domain"] = label
                break
        m_month = _MONTH_RE.search(request)
        if m_month:
            if m_month.group(1) and m_month.group(2):
                filters["deadline_month"] = f"{int(m_month.group(1)):04d}-{int(m_month.group(2)):02d}"
            elif m_month.group(3):
                filters["deadline_month"] = f"2026-{int(m_month.group(3)):02d}"
        if "자부담" in request:
            filters["constraint"] = "자부담필수"
        elif "중복" in request:
            filters["constraint"] = "중복지원불가"
        return filters

    def _route_and_parse(self, state: CurationState) -> dict[str, Any]:
        req = state["request"]
        m_pid = _POLICY_ID_RE.search(req)
        if m_pid:
            mode: Literal["curation", "single_related"] = "single_related"
            query_scope: Literal["global", "local"] = "local"
            target_pid: Optional[str] = m_pid.group(1)
            filters: dict[str, Any] = {}
        else:
            mode = "curation"
            query_scope = "global"
            target_pid = None
            filters = self._parse_filters(req)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "route_and_parse",
                "mode": mode,
                "query_scope": query_scope,
                "target_policy_id": target_pid,
                "filters": filters,
            }
        )
        return {
            "mode": mode,
            "query_scope": query_scope,
            "target_policy_id": target_pid,
            "filters": filters,
            "trace": trace,
        }

    def _gather_kg_sql_tools(self, state: CurationState) -> dict[str, Any]:
        mode = state["mode"]
        candidates: list[dict[str, Any]] = []
        overlap_warnings: list[dict[str, Any]] = []

        if mode == "single_related" and state.get("target_policy_id"):
            pid = state["target_policy_id"]
            sub = self.kg.get_policy_subgraph(pid)
            if sub:
                candidates.append(
                    {
                        "policy_id": sub["policy_id"],
                        "title": sub["title"],
                        "primary_region": sub.get("primary_region"),
                        "primary_domain": sub.get("primary_domain"),
                        "deadline_end": sub.get("deadline_end"),
                        "max_amount_krw": sub.get("max_amount_krw"),
                        "constraints": [c["label"] for c in sub.get("constraints", [])],
                    }
                )
                for rel in sub.get("related_policies", [])[:3]:
                    rel_sub = self.kg.get_policy_subgraph(rel["policy_id"])
                    if rel_sub:
                        candidates.append(
                            {
                                "policy_id": rel_sub["policy_id"],
                                "title": rel_sub["title"],
                                "primary_region": rel_sub.get("primary_region"),
                                "primary_domain": rel_sub.get("primary_domain"),
                                "deadline_end": rel_sub.get("deadline_end"),
                                "max_amount_krw": rel_sub.get("max_amount_krw"),
                                "constraints": [
                                    c["label"] for c in rel_sub.get("constraints", [])
                                ],
                            }
                        )
                    if rel.get("overlap_risk"):
                        overlap_warnings.append(rel)
        else:
            filters = state.get("filters") or {}
            candidates = self.kg.search_by_ontology(**filters, limit=4)
            if len(candidates) == 0:
                rag_seed = self.rag.search(state["request"], top_k=8, mode="hybrid")
                seen_ids = {c["policy_id"] for c in candidates}
                for hit in rag_seed:
                    if hit.policy_id in seen_ids:
                        continue
                    sub = self.kg.get_policy_subgraph(hit.policy_id)
                    if sub:
                        candidates.append(
                            {
                                "policy_id": sub["policy_id"],
                                "title": sub["title"],
                                "primary_region": sub.get("primary_region"),
                                "primary_domain": sub.get("primary_domain"),
                                "deadline_end": sub.get("deadline_end"),
                                "max_amount_krw": sub.get("max_amount_krw"),
                                "constraints": [
                                    c["label"] for c in sub.get("constraints", [])
                                ],
                            }
                        )
                        seen_ids.add(hit.policy_id)
                    if len(candidates) >= 4:
                        break

            for cand in candidates:
                for rel in self.kg.find_related_policies(cand["policy_id"], top_k=3):
                    if rel.get("overlap_risk"):
                        overlap_warnings.append(rel)

        domains_seen: list[str] = []
        targets_seen: list[str] = []
        regions_seen: list[str] = []
        filters = state.get("filters") or {}
        if filters.get("domain"):
            domains_seen.append(str(filters["domain"]))
        if filters.get("target"):
            targets_seen.append(str(filters["target"]))
        if filters.get("region"):
            regions_seen.append(str(filters["region"]))
        for cand in candidates:
            sub = self.kg.get_policy_subgraph(cand["policy_id"])
            if sub:
                domains_seen.extend(sub.get("domains", []))
                targets_seen.extend(sub.get("targets", []))
                regions_seen.extend(sub.get("regions", []))

        recalled_rules = self.memory_store.recall_rules(
            domains=list(dict.fromkeys(domains_seen)),
            targets=list(dict.fromkeys(targets_seen)),
            regions=list(dict.fromkeys(regions_seen)),
        )
        memory_rules = [r.model_dump() for r in recalled_rules]

        for cand in candidates:
            txt = self._load_notice_text(cand["policy_id"]) or ""
            matched_pats: list[str] = []
            for rule in memory_rules:
                if rule.get("rule_type") in ("parenthetical_caveat", "required_clause"):
                    pat = str(rule.get("pattern") or "").strip()
                    if pat and pat in txt and pat not in matched_pats:
                        matched_pats.append(pat)
            cand["matched_memory_patterns"] = matched_pats

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "gather_kg_sql_tools",
                "candidate_count": len(candidates),
                "candidate_ids": [c["policy_id"] for c in candidates],
                "overlap_warning_count": len(overlap_warnings),
                "recalled_memory_count": len(memory_rules),
            }
        )
        return {
            "candidate_policies": candidates,
            "overlap_warnings": overlap_warnings,
            "memory_rules": memory_rules,
            "trace": trace,
        }

    def _gather_rag_evidence(self, state: CurationState) -> dict[str, Any]:
        candidates = state.get("candidate_policies", [])
        candidate_ids = {c["policy_id"] for c in candidates}
        scope = state.get("query_scope", "global")
        hits = self.rag.search(
            state["request"],
            top_k=8,
            mode="hybrid",
            query_scope=scope,
            use_reranker=True,
            policy_ids=candidate_ids if candidate_ids else None,
        )
        evidence_dicts = [h.model_dump() for h in hits]
        covered = {h.policy_id for h in hits}
        for cand in candidates:
            pid = cand["policy_id"]
            if pid not in covered:
                per_policy = self.rag.search(
                    cand["title"],
                    top_k=1,
                    mode="hybrid",
                    query_scope="local",
                    use_reranker=True,
                    policy_ids={pid},
                )
                evidence_dicts.extend(h.model_dump() for h in per_policy)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "gather_rag_evidence",
                "evidence_chunks": len(evidence_dicts),
            }
        )
        return {"rag_evidence": evidence_dicts, "trace": trace}

    def _can_escalate(self) -> bool:
        if self.escalation_synthesizer is not None:
            return True
        if (
            isinstance(self.synthesizer, BedrockCurationSynthesizer)
            and self.escalation_model_id
            and self.escalation_model_id != self.synthesizer.model_id
        ):
            return True
        return False

    def _synthesize_package(self, state: CurationState) -> dict[str, Any]:
        attempt = state.get("attempt", 0) + 1
        is_escalation = attempt > (state.get("max_retries", 2) + 1)
        active_synth = (
            self.escalation_synthesizer
            if (is_escalation and self.escalation_synthesizer is not None)
            else self.synthesizer
        )
        model_used = (
            self.escalation_model_id
            if is_escalation
            else getattr(active_synth, "model_id", type(active_synth).__name__)
        )

        kwargs: dict[str, Any] = {
            "request": state["request"],
            "mode": state["mode"],
            "candidates": state.get("candidate_policies", []),
            "overlap_warnings": state.get("overlap_warnings", []),
            "rag_evidence": state.get("rag_evidence", []),
            "previous_violations": state.get("violations", []),
        }
        sig = inspect.signature(active_synth.synthesize)
        if "memory_rules" in sig.parameters:
            kwargs["memory_rules"] = state.get("memory_rules", [])
        if is_escalation and "model_id" in sig.parameters and self.escalation_model_id:
            kwargs["model_id"] = self.escalation_model_id

        t0 = time.perf_counter()
        pkg = active_synth.synthesize(**kwargs)
        synth_ms = int((time.perf_counter() - t0) * 1000)

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "synthesize_package",
                "attempt": attempt,
                "escalated": is_escalation,
                "model_id": model_used,
                "latency_ms": synth_ms,
                "selected_policy_ids": pkg.selected_policy_ids,
                "slide_count": len(pkg.card_news_slides),
            }
        )
        return {
            "attempt": attempt,
            "draft": pkg.model_dump(),
            "escalated": bool(state.get("escalated") or is_escalation),
            "model_used": str(model_used),
            "trace": trace,
        }

    def _verify_guardrails(self, state: CurationState) -> dict[str, Any]:
        draft = state.get("draft")
        needs_hitl = False
        hitl_reasons: list[str] = []
        hitl_density: Optional[float] = None
        hitl_missing: list[str] = []
        primary_pid = state.get("target_policy_id") or "unknown"

        if not draft:
            viols = [
                Violation(path="$", rule="schema_error", detail="생성된 결과물이 없습니다.")
            ]
        else:
            pkg = CurationPackage.model_validate(draft)
            if pkg.selected_policy_ids:
                primary_pid = pkg.selected_policy_ids[0]
            notice_texts: dict[str, str] = {}
            for pid in pkg.selected_policy_ids:
                txt = self._load_notice_text(pid)
                if txt:
                    notice_texts[pid] = txt
            has_constraints = any(
                bool(c.get("constraints")) for c in state.get("candidate_policies", [])
            )
            viols = verify_curation_package(
                pkg,
                notice_texts,
                has_constraints=has_constraints,
                memory_rules=state.get("memory_rules", []),
            )
            if notice_texts:
                extracted_txt = (
                    pkg.shorts_script
                    + " "
                    + " ".join(
                        f"{s.title} {' '.join(s.bullets)} {s.evidence_quote}"
                        for s in pkg.card_news_slides
                    )
                )
                hitl = evaluate_hitl_routing(
                    extracted_txt, "\n".join(notice_texts.values())
                )
                needs_hitl = hitl.needs_hitl_review
                hitl_reasons = hitl.reasons
                hitl_density = hitl.number_density
                hitl_missing = hitl.missing_caveats

        passed = len(viols) == 0
        viol_dicts = [v.model_dump() for v in viols]
        will_finish = (
            passed
            or (state.get("attempt", 0) > state.get("max_retries", 2) and (state.get("escalated") or not self._can_escalate()))
        )
        if needs_hitl and will_finish:
            EvalDatabase(self.db_path).enqueue_hitl_review(
                policy_id=primary_pid,
                reasons=hitl_reasons,
                request_text=state.get("request"),
                number_density=hitl_density,
                missing_caveats=hitl_missing,
            )

        if state.get("escalated"):
            EvalDatabase(self.db_path).insert_spans(
                run_id=f"curation_{abs(hash(state.get('request', ''))) % 1000000}",
                spans=[
                    SpanRecord(
                        case_id=primary_pid,
                        stage="curation_escalation",
                        status="passed" if passed else "blocked",
                        latency_ms=0,
                        model_id=state.get("model_used") or self.escalation_model_id,
                        escalated=True,
                    )
                ],
                mode="curation_agent",
                model_id=state.get("model_used") or self.escalation_model_id,
            )

        trace = list(state.get("trace", []))
        trace.append(
            {
                "node": "verify_guardrails",
                "attempt": state.get("attempt", 1),
                "passed": passed,
                "violation_count": len(viol_dicts),
                "needs_hitl_review": needs_hitl,
                "escalated": bool(state.get("escalated")),
            }
        )
        return {
            "violations": viol_dicts,
            "passed": passed,
            "needs_hitl_review": needs_hitl,
            "hitl_reasons": hitl_reasons,
            "trace": trace,
        }

    def _should_retry(self, state: CurationState) -> str:
        if state.get("passed"):
            return "end"
        if state.get("attempt", 0) <= state.get("max_retries", 2):
            return "retry"
        if not state.get("escalated") and self._can_escalate():
            return "retry"
        return "end"

    def _compile_graph(self) -> Any:
        builder = StateGraph(CurationState)
        builder.add_node("route_and_parse", self._route_and_parse)
        builder.add_node("gather_kg_sql_tools", self._gather_kg_sql_tools)
        builder.add_node("gather_rag_evidence", self._gather_rag_evidence)
        builder.add_node("synthesize_package", self._synthesize_package)
        builder.add_node("verify_guardrails", self._verify_guardrails)

        builder.set_entry_point("route_and_parse")
        builder.add_edge("route_and_parse", "gather_kg_sql_tools")
        builder.add_edge("gather_kg_sql_tools", "gather_rag_evidence")
        builder.add_edge("gather_rag_evidence", "synthesize_package")
        builder.add_edge("synthesize_package", "verify_guardrails")
        builder.add_conditional_edges(
            "verify_guardrails",
            self._should_retry,
            {"retry": "synthesize_package", "end": END},
        )
        return builder.compile()

    def run(self, request: str, *, max_retries: int = 2) -> dict[str, Any]:
        initial: CurationState = {
            "request": request,
            "mode": "curation",
            "query_scope": "global",
            "target_policy_id": None,
            "filters": {},
            "candidate_policies": [],
            "overlap_warnings": [],
            "memory_rules": [],
            "rag_evidence": [],
            "draft": None,
            "violations": [],
            "attempt": 0,
            "max_retries": max_retries,
            "passed": False,
            "needs_hitl_review": False,
            "hitl_reasons": [],
            "escalated": False,
            "model_used": getattr(
                self.synthesizer, "model_id", type(self.synthesizer).__name__
            ),
            "trace": [],
        }
        return self._graph.invoke(initial)
