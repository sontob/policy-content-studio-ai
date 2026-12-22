"""Collect public policy notices from bizinfo.go.kr and perform stratified Dev/Holdout split."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
import re
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Optional

CLOUD_EVAL_DIR = Path(__file__).resolve().parents[1]
EXISTING_DIR = CLOUD_EVAL_DIR / "data" / "notices"
GOLDEN_PATH = CLOUD_EVAL_DIR / "data" / "golden" / "golden_set.json"
CORPUS_DIR = CLOUD_EVAL_DIR / "data" / "corpus"
CORPUS_NOTICES_DIR = CORPUS_DIR / "notices"

LIST_URL = "https://www.bizinfo.go.kr/web/lay1/bbs/S1T122C128/AS/74/list.do?cpage={page}"
VIEW_URL = "https://www.bizinfo.go.kr/web/lay1/bbs/S1T122C128/AS/74/view.do?pblancId={pblanc_id}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PolicyStudioEval/1.0"
}

_SCRIPT_STYLE_RE = re.compile(r"<script[\s\S]*?</script>|<style[\s\S]*?</style>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_PBLN_RE = re.compile(r"PBLN_\d+")


def _fetch_html(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def fetch_list_ids(page: int) -> list[str]:
    raw = _fetch_html(LIST_URL.format(page=page))
    return list(dict.fromkeys(_PBLN_RE.findall(raw)))


def fetch_notice_detail(pblanc_id: str) -> Optional[dict[str, str]]:
    raw = _fetch_html(VIEW_URL.format(pblanc_id=pblanc_id))
    cleaned = _SCRIPT_STYLE_RE.sub("\n", raw)
    cleaned = _TAG_RE.sub("\n", cleaned)
    cleaned = html.unescape(cleaned)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in cleaned.splitlines()]
    lines = [ln for ln in lines if ln]

    try:
        header_idx = lines.index("지원사업 공고")
    except ValueError:
        return None

    category = lines[header_idx + 1] if header_idx + 1 < len(lines) else "기타"
    title = lines[header_idx + 2] if header_idx + 2 < len(lines) else pblanc_id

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

    body_lines = [title, *lines[start_idx:end_idx]]
    text = "\n".join(body_lines).strip()
    if len(text) < 250:
        return None

    return {
        "pblanc_id": pblanc_id,
        "category": category,
        "title": title,
        "text": text,
    }


def _sha256(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text).encode("utf-8")).hexdigest()


def collect_and_split(target_new: int = 100, delay: float = 0.2, seed: int = 42) -> None:
    CORPUS_NOTICES_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()
    all_records: list[dict[str, object]] = []

    # 1. Include existing 11 notices (locked strictly to dev split to prevent data leakage)
    golden_cats = {
        g["id"]: g["category"]
        for g in json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    }
    existing_manifest = json.loads(
        (EXISTING_DIR / "manifest.json").read_text(encoding="utf-8")
    )
    for item in existing_manifest:
        text = (EXISTING_DIR / item["filename"]).read_text(encoding="utf-8").strip()
        h = _sha256(text)
        seen_hashes.add(h)
        cid = f"DEV_{item['id']}"
        fname = f"{cid}.txt"
        (CORPUS_NOTICES_DIR / fname).write_text(text, encoding="utf-8")
        all_records.append(
            {
                "id": cid,
                "filename": fname,
                "title": item["title"],
                "category": golden_cats.get(item["id"], "기타"),
                "source": "existing_11",
                "content_hash": h,
                "char_count": len(text),
                "split": "dev",
            }
        )

    # 2. Crawl bizinfo.go.kr public announcements until target_new unique notices collected
    collected_new: list[dict[str, object]] = []
    seen_ids: set[str] = set()
    page = 1
    while len(collected_new) < target_new and page <= 30:
        ids = fetch_list_ids(page)
        new_ids = [pid for pid in ids if pid not in seen_ids]
        if not new_ids:
            print(f"[warn] page {page} yielded no new IDs; stopping.")
            break
        for pid in new_ids:
            seen_ids.add(pid)
            time.sleep(delay)
            try:
                detail = fetch_notice_detail(pid)
            except Exception as exc:
                print(f"[skip] {pid}: {exc}")
                continue
            if not detail:
                continue
            h = _sha256(detail["text"])
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            fname = f"{pid}.txt"
            (CORPUS_NOTICES_DIR / fname).write_text(detail["text"], encoding="utf-8")
            rec = {
                "id": pid,
                "filename": fname,
                "title": detail["title"],
                "category": detail["category"],
                "source": "bizinfo.go.kr",
                "content_hash": h,
                "char_count": len(detail["text"]),
                "split": "",
            }
            collected_new.append(rec)
            if len(collected_new) % 20 == 0 or len(collected_new) == target_new:
                print(f"Collected new notices: {len(collected_new)}/{target_new}", flush=True)
            if len(collected_new) >= target_new:
                break
        page += 1

    # 3. Stratified 70/30 split across newly collected notices by category
    rng = random.Random(seed)
    by_cat: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in collected_new:
        by_cat[str(rec["category"])].append(rec)

    for cat in sorted(by_cat):
        bucket = by_cat[cat]
        rng.shuffle(bucket)
        n_holdout = max(1, round(len(bucket) * 0.30)) if len(bucket) >= 2 else 0
        for idx, rec in enumerate(bucket):
            rec["split"] = "holdout" if idx < n_holdout else "dev"
        all_records.extend(bucket)

    dev_records = [r for r in all_records if r["split"] == "dev"]
    holdout_records = [r for r in all_records if r["split"] == "holdout"]

    (CORPUS_DIR / "all_manifest.json").write_text(
        json.dumps(all_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CORPUS_DIR / "dev_manifest.json").write_text(
        json.dumps(dev_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (CORPUS_DIR / "holdout_manifest.json").write_text(
        json.dumps(holdout_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"\nCorpus ready: total={len(all_records)} "
        f"(dev={len(dev_records)}, holdout={len(holdout_records)})"
    )
    cat_summary: dict[str, dict[str, int]] = defaultdict(lambda: {"dev": 0, "holdout": 0})
    for r in all_records:
        cat_summary[str(r["category"])][str(r["split"])] += 1
    for cat in sorted(cat_summary):
        counts = cat_summary[cat]
        print(f"  - {cat}: dev={counts['dev']}, holdout={counts['holdout']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect bizinfo.go.kr notices and split Dev/Holdout")
    parser.add_argument("--target", type=int, default=100, help="Number of new notices to collect")
    parser.add_argument("--delay", type=float, default=0.2, help="Polite delay between requests (sec)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for stratified split")
    args = parser.parse_args()
    collect_and_split(target_new=args.target, delay=args.delay, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
