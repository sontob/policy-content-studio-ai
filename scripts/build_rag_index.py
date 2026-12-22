"""Build persistent Hybrid RAG index (Vector + BM25) over all 111 policy notices."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.kg_store import PolicyKnowledgeGraph
from src.vector_rag import (
    BedrockTitanEmbedder,
    HybridPolicyRAG,
    LocalKoreanEmbedder,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Hybrid Policy RAG index")
    parser.add_argument(
        "--provider",
        choices=("local", "bedrock"),
        default="local",
        help="Embedding provider ('local' is $0 offline; 'bedrock' uses Titan v2)",
    )
    parser.add_argument("--region", default="ap-southeast-2")
    args = parser.parse_args()

    manifest_path = ROOT / "data" / "corpus" / "all_manifest.json"
    notices_dir = ROOT / "data" / "corpus" / "notices"
    db_path = ROOT / "data" / "policy_kg.db"
    report_path = ROOT / "reports" / "rag_summary.md"

    kg = PolicyKnowledgeGraph(db_path)
    if kg.get_stats()["policies"] == 0:
        kg.build_from_corpus(manifest_path, notices_dir)

    embedder = (
        BedrockTitanEmbedder(region_name=args.region)
        if args.provider == "bedrock"
        else LocalKoreanEmbedder()
    )
    rag = HybridPolicyRAG(db_path, embedder=embedder)
    stats = rag.build_index(manifest_path, notices_dir)

    report_path.write_text(rag.render_rag_summary_markdown(), encoding="utf-8")
    print(
        f"Built RAG index: {stats['policies']} policies, {stats['chunks']} chunks "
        f"({stats['embed_provider']}, dim={stats['embed_dim']})"
    )
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
