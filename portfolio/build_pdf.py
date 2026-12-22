"""Render the 2-page portfolio HTML to PDF and verify exact page count."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PORTFOLIO_DIR = Path(__file__).resolve().parent
DEFAULT_HTML = PORTFOLIO_DIR / "policy_studio_portfolio.html"
DEFAULT_PDF = PORTFOLIO_DIR / "policy_studio_portfolio.pdf"

BROWSER_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


def find_browser() -> Path:
    for candidate in BROWSER_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("Chrome 또는 Edge 브라우저 실행 파일을 찾지 못했습니다.")


def count_pdf_pages(pdf_path: Path) -> int:
    data = pdf_path.read_bytes()
    # Match '/Type /Page' not followed by 's' (i.e. exclude '/Type /Pages')
    return len(re.findall(rb"/Type\s*/Page(?!s)\b", data))


def build_pdf(
    html_path: Path = DEFAULT_HTML,
    pdf_path: Path = DEFAULT_PDF,
    preview_dir: Path | None = None,
) -> tuple[Path, int]:
    browser = find_browser()
    html_uri = html_path.resolve().as_uri()
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path.resolve()}",
        html_uri,
    ]
    subprocess.run(cmd, check=True)
    pages = count_pdf_pages(pdf_path)

    if preview_dir is not None:
        preview_dir.mkdir(parents=True, exist_ok=True)
        for page_num in (1, 2):
            shot_path = preview_dir / f"portfolio_page{page_num}.png"
            shot_cmd = [
                str(browser),
                "--headless=new",
                "--disable-gpu",
                "--window-size=794,1123",
                "--hide-scrollbars",
                f"--screenshot={shot_path.resolve()}",
                f"{html_uri}?page={page_num}",
            ]
            subprocess.run(shot_cmd, check=True)

    return pdf_path, pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2-page portfolio PDF.")
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    pdf_path, pages = build_pdf(preview_dir=args.preview_dir)
    print(f"Generated: {pdf_path} | pages={pages} | bytes={pdf_path.stat().st_size}")
    if pages != 2:
        raise SystemExit(f"Expected exactly 2 pages, got {pages}")


if __name__ == "__main__":
    main()
