"""Lightweight clause-level notice chunking and evidence retrieval."""

from __future__ import annotations

import re

from pydantic import BaseModel

_HEADING_RE = re.compile(
    r"^(?:\d+\.\s+|□\s*|○\s*|◦\s*|‣\s*|[ⅠⅡⅢⅣⅤ]\s+|※\s*|<\s*[^>]+>)"
)
_TOKEN_RE = re.compile(r"[가-힣A-Za-z0-9]{2,}")
_COMPACT_RE = re.compile(r"[\s·•ㆍ「」『』\"'`~()\[\]]+")


class NoticeChunk(BaseModel):
    chunk_id: str
    index: int
    heading: str
    text: str


class EvidenceMatch(BaseModel):
    chunk_id: str
    heading: str
    score: float
    snippet: str


def _is_heading(line: str) -> bool:
    return bool(_HEADING_RE.match(line.strip()))


def chunk_notice(notice_text: str, max_chars: int = 350) -> list[NoticeChunk]:
    """Split a policy announcement into heading-aware clause chunks."""
    lines = [ln.strip() for ln in notice_text.splitlines()]
    raw_blocks: list[tuple[str, str]] = []
    current_heading = "개요"
    buf: list[str] = []

    def flush() -> None:
        if not buf:
            return
        body = "\n".join(buf).strip()
        if not body:
            buf.clear()
            return
        if len(body) <= max_chars:
            raw_blocks.append((current_heading, body))
        else:
            start = 0
            while start < len(body):
                piece = body[start : start + max_chars].strip()
                if piece:
                    raw_blocks.append((current_heading, piece))
                start += max_chars
        buf.clear()

    for line in lines:
        if not line:
            flush()
            continue
        if _is_heading(line) and sum(len(x) for x in buf) >= 80:
            flush()
        if _is_heading(line):
            current_heading = line[:60]
        buf.append(line)

    flush()

    return [
        NoticeChunk(
            chunk_id=f"C{idx:02d}",
            index=idx,
            heading=heading,
            text=text,
        )
        for idx, (heading, text) in enumerate(raw_blocks, start=1)
    ]


def _tokens(text: str) -> set[str]:
    return {m.group(0).lower() for m in _TOKEN_RE.finditer(text)}


def _compact(text: str) -> str:
    return _COMPACT_RE.sub("", text).lower()


def retrieve_evidence(
    query: str,
    chunks: list[NoticeChunk],
    top_k: int = 2,
) -> list[EvidenceMatch]:
    """Rank chunks by exact-substring grounding and token overlap."""
    if not chunks or not query.strip():
        return []

    q_compact = _compact(query)
    q_tokens = _tokens(query)
    scored: list[EvidenceMatch] = []

    for ch in chunks:
        c_compact = _compact(ch.text)
        c_tokens = _tokens(ch.text)

        exact_bonus = 0.6 if (q_compact and q_compact in c_compact) else 0.0

        if q_tokens and c_tokens:
            overlap = len(q_tokens & c_tokens)
            recall = overlap / len(q_tokens)
            jaccard = overlap / len(q_tokens | c_tokens)
            lexical = 0.7 * recall + 0.3 * jaccard
        else:
            lexical = 0.0

        score = min(1.0, round(exact_bonus + (1.0 - exact_bonus) * lexical, 4))
        if score > 0:
            snippet = ch.text.replace("\n", " ")[:140]
            scored.append(
                EvidenceMatch(
                    chunk_id=ch.chunk_id,
                    heading=ch.heading,
                    score=score,
                    snippet=snippet,
                )
            )

    scored.sort(key=lambda m: (-m.score, m.chunk_id))
    return scored[:top_k]
