"""Run 25-query A/B benchmark (Baseline Vector RAG vs Hybrid KG+SQL+Agent+Guardrail)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.curation_eval import (
    build_default_eval_queries,
    render_ab_eval_markdown,
    run_ablation_study,
    run_curation_ab_benchmark,
)
from src.kg_store import PolicyKnowledgeGraph
from src.vector_rag import BedrockTitanEmbedder, HybridPolicyRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 25-query Curation A/B Benchmark")
    parser.add_argument("--titan", action="store_true", help="Also run live AWS Bedrock Titan Embed v2 A/B")
    parser.add_argument("--ablation", action="store_true", help="Run 4-stage cumulative ablation study on Titan v2")
    parser.add_argument("--rebuild-titan", action="store_true", help="Force re-indexing 580 chunks with Titan v2")
    parser.add_argument("--region", default="ap-southeast-2")
    args = parser.parse_args()

    db_path = ROOT / "data" / "policy_kg.db"
    notices_dir = ROOT / "data" / "corpus" / "notices"
    manifest_path = ROOT / "data" / "corpus" / "all_manifest.json"
    golden_path = ROOT / "data" / "golden" / "curation_eval_set.json"
    out_json = ROOT / "reports" / "curation_ab_eval.json"
    out_titan_json = ROOT / "reports" / "curation_ab_eval_titan.json"
    out_ablation_json = ROOT / "reports" / "curation_ablation_titan.json"
    out_md = ROOT / "reports" / "curation_ab_eval.md"

    kg = PolicyKnowledgeGraph(db_path)
    queries = build_default_eval_queries(kg)
    golden_path.write_text(
        json.dumps([q.model_dump() for q in queries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    local_result = run_curation_ab_benchmark(db_path, notices_dir, queries)
    out_json.write_text(
        json.dumps(local_result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    titan_result = None
    ablation_result = None
    if args.titan or args.ablation:
        titan_db = ROOT / "data" / "policy_kg_titan.db"
        titan_embedder = BedrockTitanEmbedder(region_name=args.region, dim=512)
        needs_build = args.rebuild_titan or not titan_db.exists()
        if not needs_build:
            probe_rag = HybridPolicyRAG(titan_db, embedder=titan_embedder)
            stats = probe_rag.get_stats()
            if stats["chunks"] < 500 or "titan" not in str(stats["embed_provider"]):
                needs_build = True
        if needs_build:
            shutil.copy2(db_path, titan_db)
            titan_rag = HybridPolicyRAG(titan_db, embedder=titan_embedder)
            titan_rag.build_index(manifest_path, notices_dir)

        if args.titan:
            titan_result = run_curation_ab_benchmark(
                titan_db, notices_dir, queries, embedder=titan_embedder
            )
            out_titan_json.write_text(
                json.dumps(titan_result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        elif out_titan_json.exists():
            titan_result = json.loads(out_titan_json.read_text(encoding="utf-8"))

        if args.ablation:
            ablation_result = run_ablation_study(
                titan_db, notices_dir, queries, embedder=titan_embedder
            )
            out_ablation_json.write_text(
                json.dumps(ablation_result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    out_md.write_text(
        render_ab_eval_markdown(
            local_result,
            titan_result=titan_result,
            ablation_result=ablation_result,
        ),
        encoding="utf-8",
    )

    sa = local_result["summaries"]["baseline_vector_rag"]
    sb = local_result["summaries"]["hybrid_kg_agent"]
    print(
        f"[Local] Baseline: Recall@4={sa['avg_recall_at_k']*100:.1f}%, "
        f"FilterPrec={sa['avg_filter_precision']*100:.1f}%, "
        f"Faith={sa['avg_faithfulness_rate']*100:.1f}% | "
        f"Ours: Recall@4={sb['avg_recall_at_k']*100:.1f}%, "
        f"FilterPrec={sb['avg_filter_precision']*100:.1f}%, "
        f"Faith={sb['avg_faithfulness_rate']*100:.1f}%"
    )
    if titan_result is not None:
        ta = titan_result["summaries"]["baseline_vector_rag"]
        tb = titan_result["summaries"]["hybrid_kg_agent"]
        print(
            f"[Titan] Baseline: Recall@4={ta['avg_recall_at_k']*100:.1f}%, "
            f"FilterPrec={ta['avg_filter_precision']*100:.1f}%, "
            f"Faith={ta['avg_faithfulness_rate']*100:.1f}% | "
            f"Ours: Recall@4={tb['avg_recall_at_k']*100:.1f}%, "
            f"FilterPrec={tb['avg_filter_precision']*100:.1f}%, "
            f"Faith={tb['avg_faithfulness_rate']*100:.1f}%"
        )
    if ablation_result is not None:
        print("[Titan 4-Stage Ablation]")
        for st in ablation_result["stages"]:
            print(
                f"  {st['stage_label']}: Recall@4={st['avg_recall_at_k']*100:.1f}%, "
                f"FilterPrec={st['avg_filter_precision']*100:.1f}%, "
                f"Overlap={st['overlap_detection_rate']*100:.1f}%, "
                f"Latency={st['avg_latency_ms']:.2f}ms"
            )


if __name__ == "__main__":
    main()

