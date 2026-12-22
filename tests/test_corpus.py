"""Integrity and zero-leakage tests for the 100+ notice corpus and Dev/Holdout split."""

from __future__ import annotations

import json
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"
NOTICES_DIR = CORPUS_DIR / "notices"


def test_corpus_size_and_zero_leakage() -> None:
    all_items = json.loads((CORPUS_DIR / "all_manifest.json").read_text(encoding="utf-8"))
    dev_items = json.loads((CORPUS_DIR / "dev_manifest.json").read_text(encoding="utf-8"))
    holdout_items = json.loads((CORPUS_DIR / "holdout_manifest.json").read_text(encoding="utf-8"))

    assert len(all_items) >= 100
    assert len(dev_items) + len(holdout_items) == len(all_items)
    assert len(holdout_items) >= 25

    dev_ids = {item["id"] for item in dev_items}
    holdout_ids = {item["id"] for item in holdout_items}
    assert dev_ids.isdisjoint(holdout_ids)

    dev_hashes = {item["content_hash"] for item in dev_items}
    holdout_hashes = {item["content_hash"] for item in holdout_items}
    assert dev_hashes.isdisjoint(holdout_hashes)

    # Existing 11 notices used during earlier development must NEVER appear in holdout
    assert all(item["source"] != "existing_11" for item in holdout_items)

    for item in all_items:
        p = NOTICES_DIR / item["filename"]
        assert p.is_file(), f"Missing corpus notice file: {p}"
        assert len(p.read_text(encoding="utf-8").strip()) >= 250
