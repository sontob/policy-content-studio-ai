"""Unit tests for parallel Tier 1 corpus evaluator and SLO checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.bedrock_client import BedrockFactExtractor
from src.corpus_eval import CORPUS_DIR, CORPUS_NOTICES_DIR, run_corpus_eval
from src.schema import ApplySection, FactEntry, PolicyFactTable, WhoSection


class _FakeNoticeBedrock:
    """Return a minimal valid PolicyFactTable referencing the first line of the notice."""

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        prompt = kwargs["messages"][0]["content"][0]["text"]
        notice_part = prompt.split("[공고문 원문]\n", 1)[1]
        first_line = next(
            (ln.strip() for ln in notice_part.splitlines() if len(ln.strip()) >= 6),
            "지원사업 공고",
        )
        table = PolicyFactTable(
            policy=first_line[:40],
            who=WhoSection(
                headline="지원 대상",
                all=[FactEntry(text="공고 대상자", quote=first_line[:60])],
            ),
            apply=ApplySection(),
        )
        return {
            "output": {"message": {"content": [{"text": table.model_dump_json()}]}},
            "usage": {"inputTokens": 400, "outputTokens": 120},
        }


def test_tier1_corpus_eval_parallel_and_slo_checks(tmp_path: Path) -> None:
    dev_items = json.loads((CORPUS_DIR / "dev_manifest.json").read_text(encoding="utf-8"))
    assert len(dev_items) >= 3
    assert (CORPUS_NOTICES_DIR / dev_items[0]["filename"]).is_file()

    summary, cases = run_corpus_eval(
        split="dev",
        limit=3,
        only_new=True,
        workers=2,
        version="unit_test",
        reports_dir=tmp_path,
        extractor_factory=lambda: BedrockFactExtractor(client=_FakeNoticeBedrock()),
    )

    assert summary.total == 3
    assert len(cases) == 3
    assert summary.passed_doc_leak_rate == 0.0
    assert summary.slo_checks["passed_leak_zero"] is True
    assert (tmp_path / "tier1_dev_unit_test.md").is_file()
    assert (tmp_path / "tier1_dev_unit_test.json").is_file()
