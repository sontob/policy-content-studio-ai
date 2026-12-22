"""Build the 111-notice Policy Knowledge Graph (SQLite + NetworkX) and export reports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kg_store import PolicyKnowledgeGraph


def main() -> None:
    manifest_path = ROOT / "data" / "corpus" / "all_manifest.json"
    notices_dir = ROOT / "data" / "corpus" / "notices"
    db_path = ROOT / "data" / "policy_kg.db"
    report_path = ROOT / "reports" / "kg_summary.md"
    cypher_path = ROOT / "reports" / "kg_neo4j_sample.cypher"

    kg = PolicyKnowledgeGraph(db_path)
    counts = kg.build_from_corpus(manifest_path, notices_dir)

    report_path.write_text(kg.render_summary_markdown(), encoding="utf-8")
    cypher_path.write_text(kg.export_cypher(limit_policies=15), encoding="utf-8")

    print(
        f"Built Policy KG: {counts['policies']} policies, "
        f"{counts['nodes']} nodes, {counts['edges']} edges"
    )
    print(f"Saved report: {report_path}")
    print(f"Saved Cypher sample: {cypher_path}")


if __name__ == "__main__":
    main()
