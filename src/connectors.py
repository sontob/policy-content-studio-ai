"""Multi-source public policy notice connectors (Gyeonggi, Goyang, Bizinfo)."""

from __future__ import annotations

import hashlib
import html
import re
import urllib.request
from typing import Protocol

from pydantic import BaseModel

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PolicyContentStudio/2.0"
}
_SCRIPT_STYLE_RE = re.compile(
    r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", re.IGNORECASE
)
_TAG_RE = re.compile(r"<[^>]+>")


def _fetch_html(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _clean_html_lines(raw_html: str) -> list[str]:
    cleaned = _SCRIPT_STYLE_RE.sub("\n", raw_html)
    cleaned = _TAG_RE.sub("\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    return [ln for ln in lines if ln]


def _sha256_compact(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()


class CollectedNotice(BaseModel):
    policy_id: str
    title: str
    category: str
    source: str
    source_label: str
    text: str
    url: str
    content_hash: str


class PolicySourceConnector(Protocol):
    source_id: str
    source_label: str

    def fetch_recent(self, limit: int = 3) -> list[CollectedNotice]: ...


class GyeonggiConnector:
    """경기도청 보도·공고 브리핑(gnews.gg.go.kr) 커넥터."""

    source_id = "gg_gnews"
    source_label = "경기도"
    list_url = "https://gnews.gg.go.kr/briefing/brief_gongbo.do"
    detail_url_tpl = "https://gnews.gg.go.kr/briefing/brief_gongbo_view.do?BS_CODE=s017&number={num}"

    @staticmethod
    def parse_list_html(raw_html: str) -> list[str]:
        nums = re.findall(r"brief_gongbo_view\.do[^\"']*?number=(\d+)", raw_html)
        return list(dict.fromkeys(nums))

    @classmethod
    def parse_detail_html(cls, num: str, raw_html: str) -> CollectedNotice | None:
        m_title = re.search(
            r'<h[234][^>]*class="[^"]*(?:tit|subject|view_tit)[^"]*"[^>]*>([\s\S]*?)</h[234]>',
            raw_html,
            re.IGNORECASE,
        )
        lines = _clean_html_lines(raw_html)
        title = (
            re.sub(r"\s+", " ", _TAG_RE.sub("", html.unescape(m_title.group(1)))).strip()
            if m_title
            else ""
        )
        body_match = re.search(
            r'<div[^>]*class="[^"]*(?:view_cont|board_view|article|bbs_view|content_view)[^"]*"[^>]*>([\s\S]*?)</div>',
            raw_html,
            re.IGNORECASE,
        )
        body_lines = _clean_html_lines(body_match.group(1)) if body_match else lines
        if not title and body_lines:
            title = body_lines[0][:100]
        if not title:
            title = f"경기도 공고 {num}"
        text = "\n".join([title, *body_lines]).strip()
        if len(text) < 120:
            return None
        return CollectedNotice(
            policy_id=f"GG_{num}",
            title=title[:140],
            category="경기도·지자체",
            source=cls.source_id,
            source_label=cls.source_label,
            text=text,
            url=cls.detail_url_tpl.format(num=num),
            content_hash=_sha256_compact(text),
        )

    def fetch_recent(self, limit: int = 3) -> list[CollectedNotice]:
        results: list[CollectedNotice] = []
        try:
            list_html = _fetch_html(self.list_url)
            for num in self.parse_list_html(list_html)[: limit * 2]:
                if len(results) >= limit:
                    break
                try:
                    detail_html = _fetch_html(self.detail_url_tpl.format(num=num))
                    item = self.parse_detail_html(num, detail_html)
                    if item is not None:
                        results.append(item)
                except Exception:
                    continue
        except Exception:
            return results
        return results


class GoyangConnector:
    """고양특례시청 새소식·공고(goyang.go.kr) 커넥터."""

    source_id = "goyang_bbs"
    source_label = "고양시"
    list_url = "https://www.goyang.go.kr/www/user/bbs/BD_selectBbsList.do?q_bbsCode=1030"
    detail_url_tpl = "https://www.goyang.go.kr/www/user/bbs/BD_selectBbs.do?q_bbsCode=1030&q_bbscttSn={sn}"

    @staticmethod
    def parse_list_html(raw_html: str) -> list[str]:
        sns = re.findall(r"fnView\(\s*'1030'\s*,\s*'(\d+)'", raw_html)
        return list(dict.fromkeys(sns))

    @classmethod
    def parse_detail_html(cls, sn: str, raw_html: str) -> CollectedNotice | None:
        m_title = re.search(
            r'<h[234][^>]*class="[^"]*article-subject[^"]*"[^>]*>([\s\S]*?)</h[234]>',
            raw_html,
            re.IGNORECASE,
        )
        title = (
            re.sub(r"\s+", " ", _TAG_RE.sub("", html.unescape(m_title.group(1)))).strip()
            if m_title
            else ""
        )
        m_body = re.search(
            r'<div[^>]*class="[^"]*article-detail[^"]*"[^>]*>([\s\S]*?)</div>\s*</div>',
            raw_html,
            re.IGNORECASE,
        )
        body_lines = _clean_html_lines(m_body.group(1)) if m_body else _clean_html_lines(raw_html)
        if not title and body_lines:
            title = body_lines[0][:100]
        if not title:
            title = f"고양시 공고 {sn}"
        text = "\n".join([title, *body_lines]).strip()
        if len(text) < 120:
            return None
        return CollectedNotice(
            policy_id=f"GOYANG_{sn}",
            title=title[:140],
            category="고양시·지자체",
            source=cls.source_id,
            source_label=cls.source_label,
            text=text,
            url=cls.detail_url_tpl.format(sn=sn),
            content_hash=_sha256_compact(text),
        )

    def fetch_recent(self, limit: int = 3) -> list[CollectedNotice]:
        results: list[CollectedNotice] = []
        try:
            list_html = _fetch_html(self.list_url)
            for sn in self.parse_list_html(list_html)[: limit * 2]:
                if len(results) >= limit:
                    break
                try:
                    detail_html = _fetch_html(self.detail_url_tpl.format(sn=sn))
                    item = self.parse_detail_html(sn, detail_html)
                    if item is not None:
                        results.append(item)
                except Exception:
                    continue
        except Exception:
            return results
        return results


class BizinfoConnector:
    """기업마당(bizinfo.go.kr) 지원사업 공고 커넥터."""

    source_id = "bizinfo"
    source_label = "기업마당"
    list_url = "https://www.bizinfo.go.kr/web/lay1/bbs/S1T122C128/AS/74/list.do?cpage=1"
    detail_url_tpl = "https://www.bizinfo.go.kr/web/lay1/bbs/S1T122C128/AS/74/view.do?pblancId={pid}"

    @staticmethod
    def parse_list_html(raw_html: str) -> list[str]:
        return list(dict.fromkeys(re.findall(r"PBLN_\d+", raw_html)))

    @classmethod
    def parse_detail_html(cls, pid: str, raw_html: str) -> CollectedNotice | None:
        lines = _clean_html_lines(raw_html)
        try:
            header_idx = lines.index("지원사업 공고")
        except ValueError:
            return None

        category = lines[header_idx + 1] if header_idx + 1 < len(lines) else "기업지원"
        title = lines[header_idx + 2] if header_idx + 2 < len(lines) else pid
        start_idx = next(
            (i for i, ln in enumerate(lines) if ln.startswith("소관부처·지자체")),
            header_idx + 1,
        )
        end_idx = next(
            (
                i
                for i, ln in enumerate(lines[start_idx:], start=start_idx)
                if ln.startswith("# 해시태그 목록") or ln.startswith("본 지원사업에 대한 문의")
            ),
            len(lines),
        )
        text = "\n".join([title, *lines[start_idx:end_idx]]).strip()
        if len(text) < 200:
            return None
        return CollectedNotice(
            policy_id=pid,
            title=title[:140],
            category=category,
            source=cls.source_id,
            source_label=cls.source_label,
            text=text,
            url=cls.detail_url_tpl.format(pid=pid),
            content_hash=_sha256_compact(text),
        )

    def fetch_recent(self, limit: int = 3) -> list[CollectedNotice]:
        results: list[CollectedNotice] = []
        try:
            list_html = _fetch_html(self.list_url)
            for pid in self.parse_list_html(list_html)[: limit * 2]:
                if len(results) >= limit:
                    break
                try:
                    detail_html = _fetch_html(self.detail_url_tpl.format(pid=pid))
                    item = self.parse_detail_html(pid, detail_html)
                    if item is not None:
                        results.append(item)
                except Exception:
                    continue
        except Exception:
            return results
        return results


def default_connectors() -> list[PolicySourceConnector]:
    return [GyeonggiConnector(), GoyangConnector(), BizinfoConnector()]
