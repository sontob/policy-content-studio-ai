"""Deterministic fail-closed guardrails for policy fact tables and scripts."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field

from .schema import PolicyFactTable

PAYMENT_FORMS: tuple[str, ...] = (
    "지역사랑상품권",
    "온누리상품권",
    "지역화폐",
    "상품권",
    "바우처",
    "선불카드",
    "마일리지",
    "포인트",
    "현물",
    "현금",
    "쿠폰",
)

OVERCLAIM_PATTERNS: tuple[str, ...] = (
    "누구나 신청",
    "누구나 받을",
    "누구나 지원",
    "조건 없이",
    "무조건 지급",
    "전 국민 모두",
)

_UNIT_MULTIPLIERS = {
    "십": 10,
    "백": 100,
    "천": 1_000,
    "만": 10_000,
    "억": 100_000_000,
    "조": 1_000_000_000_000,
}

_KO_NUM_RE = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(천만|백만|십만|천억|백억|십억|만|억|조|천|백|십)?"
)

_QUOTE_NOISE_RE = re.compile(r"[\s·•ㆍ「」『』\"'`~()\[\]]+")


class Violation(BaseModel):
    path: str
    rule: Literal[
        "missing_quote",
        "unstated_number",
        "unstated_payment_form",
        "overclaim",
        "schema_error",
    ]
    detail: str
    severity: Literal["block", "warn"] = "block"


class GuardrailReport(BaseModel):
    passed: bool
    total_entries: int
    blocked_count: int
    warn_count: int
    violations: list[Violation] = Field(default_factory=list)
    needs_hitl_review: bool = False
    hitl_reasons: list[str] = Field(default_factory=list)


_PAREN_CAVEAT_RE = re.compile(r"\(([^()]{2,80})\)")
_CAVEAT_KEYWORDS: tuple[str, ...] = (
    "포함",
    "제외",
    "한정",
    "이상",
    "이하",
    "이내",
    "미만",
    "기준",
    "필수",
    "불가",
    "자부담",
    "중복",
    "주민등록",
    "단,",
    "단서",
    "초과",
    "제한",
    "세대",
    "개월",
    "연령",
    "소득",
    "매출",
    "업력",
)


class HitlRoutingResult(BaseModel):
    needs_hitl_review: bool
    reasons: list[str] = Field(default_factory=list)
    source_number_count: int = 0
    extracted_number_count: int = 0
    number_density: float = 1.0
    missing_caveats: list[str] = Field(default_factory=list)


def extract_parenthetical_caveats(text: str) -> list[str]:
    """Extract parenthetical restriction/condition caveats from a policy notice."""
    caveats: list[str] = []
    seen: set[str] = set()
    for match in _PAREN_CAVEAT_RE.finditer(text):
        inner = match.group(1).strip()
        if any(kw in inner for kw in _CAVEAT_KEYWORDS):
            full = f"({inner})"
            if full not in seen:
                seen.add(full)
                caveats.append(full)
    return caveats


def evaluate_hitl_routing(
    extracted_text: str,
    notice_text: str,
    *,
    min_number_density: float = 0.5,
) -> HitlRoutingResult:
    """Detect low extracted-number density or omitted parenthetical caveats for HITL queue routing."""
    src_nums = extract_number_values(notice_text)
    ext_nums = extract_number_values(extracted_text) & src_nums
    src_count = len(src_nums)
    ext_count = len(ext_nums)
    density = round(ext_count / src_count, 4) if src_count > 0 else 1.0

    reasons: list[str] = []
    if src_count >= 2 and density < min_number_density:
        reasons.append(
            f"원문 숫자 대비 추출 밀도 저조 ({ext_count}/{src_count} = {density:.2f} < {min_number_density:.2f})"
        )

    compact_ext = re.sub(r"\s+", "", extracted_text)
    missing_caveats: list[str] = []
    for cav in extract_parenthetical_caveats(notice_text):
        inner = cav[1:-1]
        compact_cav = re.sub(r"\s+", "", cav)
        compact_inner = re.sub(r"\s+", "", inner)
        if compact_cav not in compact_ext and compact_inner not in compact_ext:
            missing_caveats.append(cav)

    if missing_caveats:
        reasons.append(
            f"원문 제한·조건 괄호 단서 누락 의심: {', '.join(missing_caveats[:3])}"
        )

    return HitlRoutingResult(
        needs_hitl_review=bool(reasons),
        reasons=reasons,
        source_number_count=src_count,
        extracted_number_count=ext_count,
        number_density=density,
        missing_caveats=missing_caveats,
    )


def _multiplier(unit: Optional[str]) -> int:
    if not unit:
        return 1
    total = 1
    for ch in unit:
        total *= _UNIT_MULTIPLIERS[ch]
    return total


def extract_number_values(text: str) -> set[float]:
    """Extract normalized numeric values, aligning Korean units with Arabic numerals."""
    values: set[float] = set()
    for match in _KO_NUM_RE.finditer(text):
        raw_num = match.group(1).replace(",", "")
        unit = match.group(2)
        try:
            base = float(raw_num)
        except ValueError:
            continue
        values.add(base * _multiplier(unit))
    return values


def _normalize_for_quote(text: str) -> str:
    return _QUOTE_NOISE_RE.sub("", text)


def quote_in_notice(quote: str, notice_text: str) -> bool:
    """Return True if the normalized quote (or all its multiline/ellipsis segments) appears in notice_text."""
    norm_notice = _normalize_for_quote(notice_text)
    norm_quote = _normalize_for_quote(quote)
    if not norm_quote:
        return False
    if norm_quote in norm_notice:
        return True
    if "\n" in quote or "..." in quote or "…" in quote:
        parts = [
            _normalize_for_quote(p)
            for p in re.split(r"\n|\.{3}|…", quote)
            if len(_normalize_for_quote(p)) >= 6
        ]
        if parts and all(part in norm_notice for part in parts):
            return True
    return False


def find_unstated_payment_forms(text: str, notice_text: str) -> list[str]:
    """Return payment-form words present in text but absent from notice_text."""
    compact_notice = re.sub(r"\s+", "", notice_text)
    compact_text = re.sub(r"\s+", "", text)
    return [
        word
        for word in PAYMENT_FORMS
        if word in compact_text and word not in compact_notice
    ]


def find_overclaims(script_or_headline: str, table: PolicyFactTable) -> list[str]:
    """Detect unconditional-eligibility overclaims when restrictions exist."""
    has_restrictions = bool(table.who.all or table.who.any_of or table.exclusions)
    if not has_restrictions:
        return []
    compact = re.sub(r"\s+", " ", script_or_headline)
    return [phrase for phrase in OVERCLAIM_PATTERNS if phrase in compact]


def validate_fact_table(
    table: PolicyFactTable,
    notice_text: str,
    draft_script: Optional[str] = None,
) -> GuardrailReport:
    """Run deterministic fail-closed checks on a PolicyFactTable and optional script."""
    notice_numbers = extract_number_values(notice_text)
    entries = table.iter_entries()
    violations: list[Violation] = []

    for path, entry in entries:
        if not quote_in_notice(entry.quote, notice_text):
            violations.append(
                Violation(
                    path=path,
                    rule="missing_quote",
                    detail=f"공고문 원문에서 근거 구절을 찾지 못했습니다: '{entry.quote}'",
                )
            )

        combined_text = entry.text if not entry.note else f"{entry.text} {entry.note}"
        entry_numbers = extract_number_values(combined_text)
        unstated_nums = sorted(n for n in entry_numbers if n not in notice_numbers)
        if unstated_nums:
            formatted = ", ".join(
                str(int(n)) if n.is_integer() else str(n) for n in unstated_nums
            )
            violations.append(
                Violation(
                    path=path,
                    rule="unstated_number",
                    detail=f"공고문에 없는 숫자가 포함되었습니다: {formatted}",
                )
            )

        bad_forms = find_unstated_payment_forms(combined_text, notice_text)
        if bad_forms:
            violations.append(
                Violation(
                    path=path,
                    rule="unstated_payment_form",
                    detail=f"공고문에 없는 지급 형태어가 포함되었습니다: {', '.join(bad_forms)}",
                )
            )

    if draft_script:
        for phrase in find_overclaims(draft_script, table):
            violations.append(
                Violation(
                    path="draft_script",
                    rule="overclaim",
                    detail=f"지원 조건/제외 대상이 있는데 과장 표현을 사용했습니다: '{phrase}'",
                )
            )
        script_numbers = extract_number_values(draft_script)
        bad_script_nums = sorted(n for n in script_numbers if n not in notice_numbers)
        if bad_script_nums:
            formatted = ", ".join(
                str(int(n)) if n.is_integer() else str(n) for n in bad_script_nums
            )
            violations.append(
                Violation(
                    path="draft_script",
                    rule="unstated_number",
                    detail=f"대본에 공고문에 없는 숫자가 포함되었습니다: {formatted}",
                )
            )

    extracted_parts = [
        f"{entry.text} {entry.note or ''} {entry.quote}" for _, entry in entries
    ]
    if draft_script:
        extracted_parts.append(draft_script)
    hitl = evaluate_hitl_routing(" ".join(extracted_parts), notice_text)

    blocked_count = sum(1 for v in violations if v.severity == "block")
    warn_count = sum(1 for v in violations if v.severity == "warn")
    return GuardrailReport(
        passed=(blocked_count == 0),
        total_entries=len(entries),
        blocked_count=blocked_count,
        warn_count=warn_count,
        violations=violations,
        needs_hitl_review=hitl.needs_hitl_review,
        hitl_reasons=hitl.reasons,
    )
