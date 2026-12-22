"""Deterministic Korean policy ontology extraction and Knowledge Graph builder."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

NodeType = Literal[
    "Policy",
    "Organization",
    "Region",
    "TargetGroup",
    "Domain",
    "BenefitType",
    "Constraint",
]

RelType = Literal[
    "ISSUED_BY",
    "APPLIES_IN",
    "TARGETS",
    "IN_DOMAIN",
    "PROVIDES",
    "HAS_CONSTRAINT",
    "SIMILAR_POLICY",
    "OVERLAP_RISK",
]

_REGION_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("서울", ("서울특별시", "서울시", "서울")),
    ("부산", ("부산광역시", "부산시", "부산")),
    ("대구", ("대구광역시", "대구시", "대구")),
    ("인천", ("인천광역시", "인천시", "인천")),
    ("광주", ("광주광역시", "광주시", "광주")),
    ("대전", ("대전광역시", "대전시", "대전")),
    ("울산", ("울산광역시", "울산시", "울산")),
    ("세종", ("세종특별자치시", "세종시", "세종")),
    (
        "경기",
        (
            "경기도",
            "경기경제자유구역",
            "고양시",
            "수원시",
            "성남시",
            "용인시",
            "화성시",
            "부천시",
            "안산시",
            "안양시",
            "평택시",
            "시흥시",
            "파주시",
            "김포시",
            "광명시",
            "의정부시",
            "남양주시",
            "하남시",
            "이천시",
            "오산시",
            "구리시",
            "포천시",
            "양주시",
        ),
    ),
    ("강원", ("강원특별자치도", "강원도", "춘천시", "원주시", "강릉시")),
    ("충북", ("충청북도", "충북", "청주시", "충주시", "제천시")),
    ("충남", ("충청남도", "충남", "천안시", "아산시", "서산시", "당진시")),
    ("전북", ("전북특별자치도", "전라북도", "전북", "전주시", "김제시", "익산시", "군산시")),
    ("전남", ("전라남도", "전남", "여수시", "순천시", "목포시", "광양시", "나주시")),
    ("경북", ("경상북도", "경북", "경주시", "포항시", "구미시", "안동시", "김천시")),
    ("경남", ("경상남도", "경남", "창원시", "김해시", "진주시", "양산시", "거제시")),
    ("제주", ("제주특별자치도", "제주도", "제주시", "서귀포시")),
)

_TARGET_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("청년", ("청년", "만 18세", "만 19세", "만 34세", "만 39세")),
    ("중소기업", ("중소기업", "중견기업", "벤처기업", "참여기업", "도내 기업", "관내 기업")),
    ("소상공인", ("소상공인", "자영업자", "전통시장", "소기업")),
    ("창업·예비창업", ("예비창업", "창업기업", "스타트업", "초기창업", "신규창업", "창업자")),
    ("장애인", ("장애인", "장애 정도")),
    ("신혼부부", ("신혼부부", "예비부부")),
    ("농·어업인", ("어업인", "농업인", "임업인", "어촌", "양식업", "농가")),
    ("아동·청소년·학생", ("아동", "청소년", "학생", "교복", "대안교육")),
    ("구직자·미취업", ("구직자", "미취업", "실업자", "취업준비")),
)

_DOMAIN_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("창업·사업화", ("창업", "사업화", "시제품", "비즈니스 모델", "액셀러레이팅")),
    ("금융·자금", ("융자", "보증", "이차보전", "운전자금", "시설자금", "대출", "지원금", "정착자금")),
    ("수출·해외진출", ("수출", "해외진출", "전시회", "박람회", "글로벌", "바이어")),
    ("R&D·기술", ("r&d", "연구개발", "기술개발", "실증", "지식재산", "특허", "ai", "디지털")),
    ("인력·채용", ("채용", "인력", "고용", "인건비", "일자리")),
    ("주거", ("주거", "월세", "전세", "임차료", "임대주택", "주택")),
    ("복지·체육", ("스포츠", "강좌", "이용권", "체육", "복지", "돌봄", "의료")),
    ("교육", ("교육", "교복", "장학", "학습", "훈련", "강좌")),
    ("교통", ("k-패스", "교통", "대중교통", "환급", "버스", "지하철")),
    ("농림·수산", ("어업", "어촌", "양식", "농업", "수산", "축산", "임업")),
    ("인증·규제", ("인증", "iso", "특허", "품질경영", "규제")),
)

_BENEFIT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("보조금·지원금", ("지원금", "보조금", "장려금", "정착자금", "사업비", "제작비", "환급")),
    ("융자·보증", ("융자", "대출", "보증", "이차보전", "금리")),
    ("바우처·이용권", ("바우처", "이용권", "상품권", "쿠폰", "포인트")),
    ("컨설팅·멘토링", ("컨설팅", "멘토링", "자문", "코칭")),
    ("마케팅·홍보", ("마케팅", "홍보", "브랜딩", "판로")),
    ("교육·훈련", ("교육", "훈련", "특강", "아카데미", "세미나")),
    ("전시·판로", ("전시회", "박람회", "상담회", "부스")),
)

_CONSTRAINT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("중복지원불가", re.compile(r"중복\s*(?:지원|수혜|신청)?\s*(?:불가|제한|제외)|타\s*사업.*중복")),
    ("자부담필수", re.compile(r"자부담|자기부담|민간부담금")),
    ("연령제한", re.compile(r"만\s*\d+\s*세|연령\s*(?:기준|제한)")),
    ("거주지제한", re.compile(r"주민등록|실제\s*거주|관내\s*거주|소재지")),
    ("소득·매출제한", re.compile(r"중위소득|연매출|소득\s*기준|기초생활|차상위")),
    ("업력제한", re.compile(r"업력|창업\s*\d+\s*년|경력\s*\d+\s*년")),
)

_QUOTED_TITLE_RE = re.compile(r"[「『<]([^」』>]{4,80})[」』>]")
_DATE_RANGE_RE = re.compile(
    r"(20\d{2}[.\-/]\s*\d{1,2}[.\-/]\s*\d{1,2})\s*[~～\-]\s*(20\d{2}[.\-/]\s*\d{1,2}[.\-/]\s*\d{1,2})"
)
_SINGLE_DEADLINE_RE = re.compile(r"(20\d{2})[.\-/]\s*(\d{1,2})[.\-/]\s*(\d{1,2})\s*(?:까지|마감)")
_SHORT_DEADLINE_RE = re.compile(r"\((\d{1,2})\.(\d{1,2})마감\)")
_AMOUNT_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(억\s*원|억원|천만\s*원|천만원|백만\s*원|백만원|만\s*원|만원|원)"
)
_KNOWN_ORG_RE = re.compile(
    r"(고양시|서울특별시|서울시|김제시|경주시|포항테크노파크|경기경제자유구역청|"
    r"경기도|국토교통부|문화체육관광부|중소벤처기업부|보건복지부|과학기술정보통신부)"
)


class KGNode(BaseModel):
    node_id: str
    node_type: NodeType
    label: str
    props: dict[str, Any] = Field(default_factory=dict)


class KGEdge(BaseModel):
    src_id: str
    rel_type: RelType
    dst_id: str
    weight: float = 1.0
    evidence_quote: Optional[str] = None


class ExtractedPolicyProfile(BaseModel):
    policy_id: str
    title: str
    split: str
    source: str
    content_hash: str
    issuer: Optional[str] = None
    executor: Optional[str] = None
    regions: list[str] = Field(default_factory=list)
    targets: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    benefits: list[str] = Field(default_factory=list)
    constraints: list[tuple[str, str]] = Field(default_factory=list)
    deadline_start: Optional[str] = None
    deadline_end: Optional[str] = None
    deadline_month: Optional[str] = None
    max_amount_krw: Optional[int] = None


def _extract_bizinfo_sections(text: str) -> dict[str, str]:
    headers = (
        "소관부처·지자체",
        "사업수행기관",
        "신청기간",
        "사업개요",
        "사업신청 방법",
        "문의처",
    )
    sections: dict[str, str] = {}
    current: Optional[str] = None
    buf: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line in headers:
            if current is not None:
                sections[current] = "\n".join(buf).strip()
            current = line
            buf = []
        elif current is not None:
            buf.append(line)
    if current is not None:
        sections[current] = "\n".join(buf).strip()
    return sections


def _clean_existing_title(raw_title: str) -> str:
    cleaned = re.sub(r"\.(?:hwpx|hwp|pdf|txt)$", "", raw_title, flags=re.IGNORECASE)
    cleaned = re.sub(r"^\d+_\d+_|^\d+_", "", cleaned)
    cleaned = re.sub(r"^-\s*|\s*-$", "", cleaned).strip()
    return cleaned.replace("_", " ")


def _extract_real_title(meta: dict[str, Any], text: str, sections: dict[str, str]) -> str:
    raw_title = str(meta.get("title") or "").strip()
    if raw_title and raw_title != "행사정보":
        return _clean_existing_title(raw_title)

    overview = sections.get("사업개요", "")
    search_space = overview or text[:800]
    for match in _QUOTED_TITLE_RE.finditer(search_space):
        cand = " ".join(match.group(1).split())
        if len(cand) >= 4 and not cand.startswith("붙임"):
            return cand

    for line in search_space.splitlines():
        line = line.strip(" ☞※-·")
        if len(line) >= 6 and re.search(r"사업|공고|모집|지원|안내|전시|박람회", line):
            return line[:70]

    for line in text.splitlines():
        line = line.strip()
        if line and line != "행사정보":
            return line[:70]
    return str(meta.get("id") or "정책공고")


def _normalize_date(raw: str) -> Optional[str]:
    m = re.match(r"(20\d{2})[.\-/]\s*(\d{1,2})[.\-/]\s*(\d{1,2})", raw.strip())
    if not m:
        return None
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def _extract_deadline(
    raw_title: str,
    text: str,
    sections: dict[str, str],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    period_text = sections.get("신청기간") or text[:1000]
    m_range = _DATE_RANGE_RE.search(period_text)
    if m_range:
        start = _normalize_date(m_range.group(1))
        end = _normalize_date(m_range.group(2))
        month = end[:7] if end else (start[:7] if start else None)
        return start, end, month

    m_single = _SINGLE_DEADLINE_RE.search(period_text)
    if m_single:
        end = f"{int(m_single.group(1)):04d}-{int(m_single.group(2)):02d}-{int(m_single.group(3)):02d}"
        return None, end, end[:7]

    m_short = _SHORT_DEADLINE_RE.search(raw_title)
    if m_short:
        end = f"2026-{int(m_short.group(1)):02d}-{int(m_short.group(2)):02d}"
        return None, end, end[:7]

    return None, None, None


def _extract_max_amount_krw(text: str) -> Optional[int]:
    unit_map = {
        "원": 1,
        "만원": 10_000,
        "백만원": 1_000_000,
        "천만원": 10_000_000,
        "억원": 100_000_000,
    }
    best: Optional[int] = None
    for match in _AMOUNT_RE.finditer(text):
        num_str = match.group(1).replace(",", "")
        unit_str = re.sub(r"\s+", "", match.group(2))
        try:
            val = int(round(float(num_str) * unit_map[unit_str]))
        except (ValueError, KeyError):
            continue
        if 10_000 <= val <= 10_000_000_000:
            if best is None or val > best:
                best = val
    return best


def _match_taxonomy(text_lower: str, rules: tuple[tuple[str, tuple[str, ...]], ...]) -> list[str]:
    found: list[str] = []
    for label, keywords in rules:
        if any(kw in text_lower for kw in keywords):
            found.append(label)
    return found


def _extract_constraints(text: str) -> list[tuple[str, str]]:
    results: list[tuple[str, str]] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if len(line) < 4:
            continue
        for label, pattern in _CONSTRAINT_PATTERNS:
            if label in seen:
                continue
            if pattern.search(line):
                seen.add(label)
                results.append((label, line[:120]))
    return results


def extract_policy_profile(meta: dict[str, Any], text: str) -> ExtractedPolicyProfile:
    """Extract ontology entities, deadlines, amounts, and evidence quotes from a notice."""
    sections = _extract_bizinfo_sections(text)
    raw_title = str(meta.get("title") or "")
    title = _extract_real_title(meta, text, sections)

    issuer = sections.get("소관부처·지자체") or None
    executor = sections.get("사업수행기관") or None
    if issuer is None:
        m_org = _KNOWN_ORG_RE.search(f"{raw_title}\n{text[:600]}")
        if m_org:
            issuer = m_org.group(1)

    region_space = " ".join(
        p for p in (issuer, executor, title, text[:900]) if p
    )
    regions = _match_taxonomy(region_space.lower(), _REGION_KEYWORDS)
    if not regions:
        regions = ["전국"]

    full_lower = f"{title}\n{text}".lower()
    targets = _match_taxonomy(full_lower, _TARGET_KEYWORDS)
    if not targets:
        targets = ["일반시민"]

    domains = _match_taxonomy(full_lower, _DOMAIN_KEYWORDS)
    meta_cat = str(meta.get("category") or "").strip()
    if meta_cat and meta_cat != "품목별 법정의무 인증제도" and meta_cat not in domains:
        domains.insert(0, meta_cat)
    if not domains:
        domains = ["기업지원"]

    benefits = _match_taxonomy(full_lower, _BENEFIT_KEYWORDS)
    if not benefits:
        benefits = ["보조금·지원금"]

    constraints = _extract_constraints(text)
    d_start, d_end, d_month = _extract_deadline(raw_title, text, sections)
    max_amount = _extract_max_amount_krw(text)

    return ExtractedPolicyProfile(
        policy_id=str(meta["id"]),
        title=title,
        split=str(meta.get("split") or "dev"),
        source=str(meta.get("source") or "unknown"),
        content_hash=str(meta.get("content_hash") or ""),
        issuer=issuer,
        executor=executor,
        regions=regions,
        targets=targets,
        domains=domains,
        benefits=benefits,
        constraints=constraints,
        deadline_start=d_start,
        deadline_end=d_end,
        deadline_month=d_month,
        max_amount_krw=max_amount,
    )


def _node_id(node_type: NodeType, label: str) -> str:
    return f"{node_type}:{label}"


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _profile_similarity(a: ExtractedPolicyProfile, b: ExtractedPolicyProfile) -> float:
    score = (
        0.35 * _jaccard(set(a.domains), set(b.domains))
        + 0.30 * _jaccard(set(a.targets), set(b.targets))
        + 0.20 * _jaccard(set(a.regions), set(b.regions))
        + 0.15 * _jaccard(set(a.benefits), set(b.benefits))
    )
    return round(score, 4)


def build_graph_records(
    profiles: list[ExtractedPolicyProfile],
    *,
    similarity_threshold: float = 0.45,
    max_neighbors: int = 5,
) -> tuple[list[KGNode], list[KGEdge]]:
    """Convert extracted policy profiles into deduplicated KG nodes and edges."""
    nodes_by_id: dict[str, KGNode] = {}
    edges: list[KGEdge] = []

    def ensure_node(node_type: NodeType, label: str, props: Optional[dict[str, Any]] = None) -> str:
        nid = label if node_type == "Policy" else _node_id(node_type, label)
        if nid not in nodes_by_id:
            nodes_by_id[nid] = KGNode(
                node_id=nid,
                node_type=node_type,
                label=label if node_type != "Policy" else (props or {}).get("title", label),
                props=props or {},
            )
        return nid

    for p in profiles:
        p_nid = ensure_node(
            "Policy",
            p.policy_id,
            {
                "policy_id": p.policy_id,
                "title": p.title,
                "split": p.split,
                "source": p.source,
                "deadline_month": p.deadline_month,
                "max_amount_krw": p.max_amount_krw,
            },
        )
        if p.issuer:
            org_nid = ensure_node("Organization", p.issuer)
            edges.append(KGEdge(src_id=p_nid, rel_type="ISSUED_BY", dst_id=org_nid))
        for region in p.regions:
            r_nid = ensure_node("Region", region)
            edges.append(KGEdge(src_id=p_nid, rel_type="APPLIES_IN", dst_id=r_nid))
        for target in p.targets:
            t_nid = ensure_node("TargetGroup", target)
            edges.append(KGEdge(src_id=p_nid, rel_type="TARGETS", dst_id=t_nid))
        for domain in p.domains:
            d_nid = ensure_node("Domain", domain)
            edges.append(KGEdge(src_id=p_nid, rel_type="IN_DOMAIN", dst_id=d_nid))
        for benefit in p.benefits:
            b_nid = ensure_node("BenefitType", benefit)
            edges.append(KGEdge(src_id=p_nid, rel_type="PROVIDES", dst_id=b_nid))
        for c_label, c_quote in p.constraints:
            c_nid = ensure_node("Constraint", c_label)
            edges.append(
                KGEdge(
                    src_id=p_nid,
                    rel_type="HAS_CONSTRAINT",
                    dst_id=c_nid,
                    evidence_quote=c_quote,
                )
            )

    ban_quote_by_id: dict[str, str] = {}
    for p in profiles:
        for c_label, c_quote in p.constraints:
            if c_label == "중복지원불가":
                ban_quote_by_id[p.policy_id] = c_quote
                break

    for a in profiles:
        scored: list[tuple[float, ExtractedPolicyProfile]] = []
        for b in profiles:
            if a.policy_id == b.policy_id:
                continue
            sim = _profile_similarity(a, b)
            if sim >= similarity_threshold:
                scored.append((sim, b))
        scored.sort(key=lambda item: (-item[0], item[1].policy_id))

        for sim, b in scored[:max_neighbors]:
            edges.append(
                KGEdge(
                    src_id=a.policy_id,
                    rel_type="SIMILAR_POLICY",
                    dst_id=b.policy_id,
                    weight=sim,
                )
            )
            has_ban = (a.policy_id in ban_quote_by_id) or (b.policy_id in ban_quote_by_id)
            shared_target = bool(set(a.targets) & set(b.targets))
            shared_scope = bool(set(a.regions) & set(b.regions)) or bool(
                set(a.domains) & set(b.domains)
            )
            if has_ban and shared_target and shared_scope:
                quote = ban_quote_by_id.get(a.policy_id) or ban_quote_by_id.get(b.policy_id)
                edges.append(
                    KGEdge(
                        src_id=a.policy_id,
                        rel_type="OVERLAP_RISK",
                        dst_id=b.policy_id,
                        weight=sim,
                        evidence_quote=quote,
                    )
                )

    return list(nodes_by_id.values()), edges
