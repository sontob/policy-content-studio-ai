"""Collect unique policy notices from storage/runs/*/notice.json and tests/fixtures/."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "notices"
FIXTURES = [
    ROOT / "tests" / "fixtures" / "kpass-notice.txt",
    ROOT / "tests" / "fixtures" / "youth-rent-notice.txt",
]


def safe_filename(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", title).strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned[:45] or "notice"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    items: list[dict[str, str]] = []

    runs_dir = ROOT / "storage" / "runs"
    if runs_dir.is_dir():
        for run_path in sorted(runs_dir.iterdir()):
            notice_file = run_path / "notice.json"
            if not notice_file.is_file():
                continue
            try:
                data = json.loads(notice_file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            text = (
                data.get("text")
                or data.get("noticeText")
                or data.get("rawText")
                or ""
            ).strip()
            if len(text) < 80:
                continue
            key = text[:80]
            if key in seen:
                continue
            seen.add(key)
            title = (
                str(data.get("fileName") or "").strip()
                or text.splitlines()[0].strip()
            )
            items.append(
                {
                    "title": title,
                    "source": notice_file.relative_to(ROOT).as_posix(),
                    "text": text,
                }
            )

    for fx in FIXTURES:
        if not fx.is_file():
            continue
        text = fx.read_text(encoding="utf-8").strip()
        if len(text) < 80:
            continue
        key = text[:80]
        if key in seen:
            continue
        seen.add(key)
        items.append(
            {
                "title": fx.stem,
                "source": fx.relative_to(ROOT).as_posix(),
                "text": text,
            }
        )

    manifest: list[dict[str, object]] = []
    for idx, item in enumerate(items, start=1):
        num = f"{idx:02d}"
        filename = f"{num}_{safe_filename(item['title'])}.txt"
        (OUT_DIR / filename).write_text(item["text"], encoding="utf-8")
        manifest.append(
            {
                "id": num,
                "filename": filename,
                "title": item["title"],
                "source": item["source"],
                "char_count": len(item["text"]),
            }
        )

    (OUT_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Extracted notices: {len(manifest)}")
    for entry in manifest:
        print(f"{entry['id']} | {entry['filename']} | {entry['char_count']}자")


if __name__ == "__main__":
    main()
