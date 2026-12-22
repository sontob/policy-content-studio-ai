"""SQLite + NetworkX Knowledge Graph store with Neo4j Cypher export."""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import networkx as nx

from .ontology import (
    ExtractedPolicyProfile,
    KGEdge,
    KGNode,
    build_graph_records,
    extract_policy_profile,
)

SQL_DIR = Path(__file__).resolve().parents[1] / "sql"
SCHEMA_PATH = SQL_DIR / "schema.sql"


def _cypher_escape(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _cypher_var(node_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", node_id)
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"n_{cleaned}"
    return cleaned


class PolicyKnowledgeGraph:
    """Persist and query the Korean policy Knowledge Graph via SQLite and NetworkX."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_schema(self) -> None:
        ddl = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._connect() as conn:
            conn.executescript(ddl)

    def build_from_corpus(
        self,
        manifest_path: Path,
        notices_dir: Path,
        *,
        similarity_threshold: float = 0.45,
        max_neighbors: int = 5,
    ) -> dict[str, int]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        profiles: list[ExtractedPolicyProfile] = []
        for meta in manifest:
            notice_path = notices_dir / meta["filename"]
            text = notice_path.read_text(encoding="utf-8")
            profiles.append(extract_policy_profile(meta, text))

        nodes, edges = build_graph_records(
            profiles,
            similarity_threshold=similarity_threshold,
            max_neighbors=max_neighbors,
        )

        with self._connect() as conn:
            conn.execute("DELETE FROM kg_edges")
            conn.execute("DELETE FROM kg_nodes")
            conn.execute("DELETE FROM policies")

            conn.executemany(
                """
                INSERT INTO policies (
                    policy_id, title, split, source, issuer, executor,
                    primary_region, primary_domain, deadline_start, deadline_end,
                    deadline_month, max_amount_krw, has_duplicate_ban, has_self_pay,
                    content_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.policy_id,
                        p.title,
                        p.split,
                        p.source,
                        p.issuer,
                        p.executor,
                        p.regions[0] if p.regions else None,
                        p.domains[0] if p.domains else None,
                        p.deadline_start,
                        p.deadline_end,
                        p.deadline_month,
                        p.max_amount_krw,
                        int(any(c[0] == "중복지원불가" for c in p.constraints)),
                        int(any(c[0] == "자부담필수" for c in p.constraints)),
                        p.content_hash,
                    )
                    for p in profiles
                ],
            )
            conn.executemany(
                """
                INSERT INTO kg_nodes (node_id, node_type, label, props_json)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (
                        n.node_id,
                        n.node_type,
                        n.label,
                        json.dumps(n.props, ensure_ascii=False),
                    )
                    for n in nodes
                ],
            )
            conn.executemany(
                """
                INSERT INTO kg_edges (src_id, rel_type, dst_id, weight, evidence_quote)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (e.src_id, e.rel_type, e.dst_id, e.weight, e.evidence_quote)
                    for e in edges
                ],
            )

        self._load_graph_objects(nodes, edges)
        return {
            "policies": len(profiles),
            "nodes": len(nodes),
            "edges": len(edges),
        }

    def _load_graph_objects(self, nodes: list[KGNode], edges: list[KGEdge]) -> None:
        g = nx.MultiDiGraph()
        for n in nodes:
            g.add_node(
                n.node_id,
                node_type=n.node_type,
                label=n.label,
                props=n.props,
            )
        for e in edges:
            g.add_edge(
                e.src_id,
                e.dst_id,
                key=e.rel_type,
                rel_type=e.rel_type,
                weight=e.weight,
                evidence_quote=e.evidence_quote,
            )
        self.graph = g

    def load_from_db(self) -> None:
        with self._connect() as conn:
            node_rows = conn.execute(
                "SELECT node_id, node_type, label, props_json FROM kg_nodes"
            ).fetchall()
            edge_rows = conn.execute(
                "SELECT src_id, rel_type, dst_id, weight, evidence_quote FROM kg_edges"
            ).fetchall()

        nodes = [
            KGNode(
                node_id=r["node_id"],
                node_type=r["node_type"],
                label=r["label"],
                props=json.loads(r["props_json"] or "{}"),
            )
            for r in node_rows
        ]
        edges = [
            KGEdge(
                src_id=r["src_id"],
                rel_type=r["rel_type"],
                dst_id=r["dst_id"],
                weight=float(r["weight"]),
                evidence_quote=r["evidence_quote"],
            )
            for r in edge_rows
        ]
        self._load_graph_objects(nodes, edges)

    def _ensure_loaded(self) -> None:
        if self.graph.number_of_nodes() == 0:
            self.load_from_db()

    def _neighbors_by_rel(self, policy_id: str, rel_type: str) -> list[str]:
        if policy_id not in self.graph:
            return []
        labels: list[str] = []
        for _, dst, data in self.graph.out_edges(policy_id, data=True):
            if data.get("rel_type") == rel_type:
                labels.append(self.graph.nodes[dst]["label"])
        return labels

    def _fetch_policy_rows(self, policy_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not policy_ids:
            return {}
        placeholders = ",".join("?" for _ in policy_ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM policies WHERE policy_id IN ({placeholders})",
                policy_ids,
            ).fetchall()
        return {r["policy_id"]: dict(r) for r in rows}

    def find_related_policies(
        self,
        policy_id: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Find similar and overlap-risk policies for single-policy review sheets."""
        self._ensure_loaded()
        if policy_id not in self.graph:
            return []

        src_regions = set(self._neighbors_by_rel(policy_id, "APPLIES_IN"))
        src_targets = set(self._neighbors_by_rel(policy_id, "TARGETS"))
        src_domains = set(self._neighbors_by_rel(policy_id, "IN_DOMAIN"))

        candidates: dict[str, dict[str, Any]] = {}
        for _, dst, data in self.graph.out_edges(policy_id, data=True):
            rel = data.get("rel_type")
            if rel not in ("SIMILAR_POLICY", "OVERLAP_RISK"):
                continue
            entry = candidates.setdefault(
                dst,
                {
                    "policy_id": dst,
                    "title": self.graph.nodes[dst]["label"],
                    "score": float(data.get("weight", 0.0)),
                    "overlap_risk": False,
                    "evidence_quote": None,
                },
            )
            if rel == "OVERLAP_RISK":
                entry["overlap_risk"] = True
                entry["evidence_quote"] = data.get("evidence_quote")
            else:
                entry["score"] = max(entry["score"], float(data.get("weight", 0.0)))

        meta_by_id = self._fetch_policy_rows(list(candidates.keys()))
        results: list[dict[str, Any]] = []
        for dst, entry in candidates.items():
            dst_regions = set(self._neighbors_by_rel(dst, "APPLIES_IN"))
            dst_targets = set(self._neighbors_by_rel(dst, "TARGETS"))
            dst_domains = set(self._neighbors_by_rel(dst, "IN_DOMAIN"))
            meta = meta_by_id.get(dst, {})
            results.append(
                {
                    **entry,
                    "primary_region": meta.get("primary_region"),
                    "primary_domain": meta.get("primary_domain"),
                    "deadline_end": meta.get("deadline_end"),
                    "shared_regions": sorted(src_regions & dst_regions),
                    "shared_targets": sorted(src_targets & dst_targets),
                    "shared_domains": sorted(src_domains & dst_domains),
                }
            )

        results.sort(
            key=lambda r: (
                not r["overlap_risk"],
                -r["score"],
                r["policy_id"],
            )
        )
        return results[:top_k]

    def search_by_ontology(
        self,
        *,
        region: Optional[str] = None,
        target: Optional[str] = None,
        domain: Optional[str] = None,
        benefit: Optional[str] = None,
        constraint: Optional[str] = None,
        deadline_month: Optional[str] = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        """Intersect graph entity filters and SQL metadata for curation shorts."""
        self._ensure_loaded()
        filter_specs = [
            ("Region", region),
            ("TargetGroup", target),
            ("Domain", domain),
            ("BenefitType", benefit),
            ("Constraint", constraint),
        ]

        candidate_ids: Optional[set[str]] = None
        for node_type, label in filter_specs:
            if not label:
                continue
            nid = f"{node_type}:{label}"
            if nid not in self.graph:
                return []
            matched = {
                src
                for src, _, _ in self.graph.in_edges(nid, data=True)
                if self.graph.nodes[src].get("node_type") == "Policy"
            }
            candidate_ids = matched if candidate_ids is None else (candidate_ids & matched)
            if not candidate_ids:
                return []

        query = "SELECT * FROM policies WHERE 1=1"
        params: list[Any] = []
        if candidate_ids is not None:
            placeholders = ",".join("?" for _ in candidate_ids)
            query += f" AND policy_id IN ({placeholders})"
            params.extend(sorted(candidate_ids))
        if deadline_month:
            query += " AND deadline_month = ?"
            params.append(deadline_month)
        query += " ORDER BY (max_amount_krw IS NULL), max_amount_krw DESC, policy_id LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            pid = r["policy_id"]
            results.append(
                {
                    **dict(r),
                    "regions": self._neighbors_by_rel(pid, "APPLIES_IN"),
                    "targets": self._neighbors_by_rel(pid, "TARGETS"),
                    "domains": self._neighbors_by_rel(pid, "IN_DOMAIN"),
                    "benefits": self._neighbors_by_rel(pid, "PROVIDES"),
                    "constraints": self._neighbors_by_rel(pid, "HAS_CONSTRAINT"),
                }
            )
        return results

    def get_policy_subgraph(self, policy_id: str) -> dict[str, Any]:
        self._ensure_loaded()
        meta = self._fetch_policy_rows([policy_id]).get(policy_id)
        if not meta:
            return {}
        return {
            **meta,
            "regions": self._neighbors_by_rel(policy_id, "APPLIES_IN"),
            "targets": self._neighbors_by_rel(policy_id, "TARGETS"),
            "domains": self._neighbors_by_rel(policy_id, "IN_DOMAIN"),
            "benefits": self._neighbors_by_rel(policy_id, "PROVIDES"),
            "constraints": [
                {
                    "label": self.graph.nodes[dst]["label"],
                    "evidence_quote": data.get("evidence_quote"),
                }
                for _, dst, data in self.graph.out_edges(policy_id, data=True)
                if data.get("rel_type") == "HAS_CONSTRAINT"
            ],
            "related_policies": self.find_related_policies(policy_id, top_k=5),
        }

    def get_stats(self) -> dict[str, Any]:
        self._ensure_loaded()
        node_counts = Counter(
            data["node_type"] for _, data in self.graph.nodes(data=True)
        )
        edge_counts = Counter(
            data["rel_type"] for _, _, data in self.graph.edges(data=True)
        )
        with self._connect() as conn:
            policy_count = conn.execute("SELECT COUNT(*) FROM policies").fetchone()[0]
            top_regions = [
                dict(r)
                for r in conn.execute(
                    "SELECT primary_region AS region, COUNT(*) AS cnt FROM policies "
                    "GROUP BY primary_region ORDER BY cnt DESC LIMIT 6"
                ).fetchall()
            ]
            top_domains = [
                dict(r)
                for r in conn.execute(
                    "SELECT primary_domain AS domain, COUNT(*) AS cnt FROM policies "
                    "GROUP BY primary_domain ORDER BY cnt DESC LIMIT 6"
                ).fetchall()
            ]
        return {
            "policies": policy_count,
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "nodes_by_type": dict(node_counts),
            "edges_by_type": dict(edge_counts),
            "top_regions": top_regions,
            "top_domains": top_domains,
        }

    def query_analytics_v3(self) -> dict[str, list[dict[str, Any]]]:
        with self._connect() as conn:
            q7 = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        COALESCE(primary_region, '미분류') AS primary_region,
                        COALESCE(primary_domain, '미분류') AS primary_domain,
                        COUNT(*) AS policy_count,
                        SUM(has_duplicate_ban) AS duplicate_ban_count,
                        SUM(has_self_pay) AS self_pay_count
                    FROM policies
                    GROUP BY primary_region, primary_domain
                    ORDER BY policy_count DESC, primary_region, primary_domain
                    """
                ).fetchall()
            ]
            q8 = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        e.rel_type,
                        COALESCE(n.label, '정책간_경합') AS constraint_or_pair,
                        COUNT(*) AS edge_count
                    FROM kg_edges e
                    LEFT JOIN kg_nodes n
                      ON n.node_id = e.dst_id
                     AND e.rel_type = 'HAS_CONSTRAINT'
                    WHERE e.rel_type IN ('HAS_CONSTRAINT', 'OVERLAP_RISK')
                    GROUP BY e.rel_type, constraint_or_pair
                    ORDER BY e.rel_type, edge_count DESC
                    """
                ).fetchall()
            ]
            q9 = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT
                        COALESCE(deadline_month, '상시·미기재') AS deadline_month,
                        COUNT(*) AS policy_count,
                        MAX(max_amount_krw) AS max_amount_krw,
                        ROUND(AVG(CASE WHEN max_amount_krw IS NOT NULL THEN max_amount_krw END), 0) AS avg_amount_krw
                    FROM policies
                    GROUP BY deadline_month
                    ORDER BY deadline_month DESC
                    """
                ).fetchall()
            ]
        return {"Q7": q7, "Q8": q8, "Q9": q9}

    def export_cypher(self, limit_policies: Optional[int] = None) -> str:
        """Export Neo4j-compatible MERGE Cypher statements for the KG (or a policy subset)."""
        self._ensure_loaded()
        policy_ids = sorted(
            nid
            for nid, data in self.graph.nodes(data=True)
            if data.get("node_type") == "Policy"
        )
        if limit_policies is not None:
            policy_ids = policy_ids[:limit_policies]
        allowed_policies = set(policy_ids)

        selected_edges: list[tuple[str, str, dict[str, Any]]] = []
        selected_nodes: set[str] = set(allowed_policies)
        for src, dst, data in self.graph.edges(data=True):
            if src not in allowed_policies:
                continue
            dst_type = self.graph.nodes[dst].get("node_type")
            if dst_type == "Policy" and dst not in allowed_policies:
                continue
            selected_edges.append((src, dst, data))
            selected_nodes.add(dst)

        lines: list[str] = ["// Policy Content Studio v3 - Neo4j Cypher Export"]
        for nid in sorted(selected_nodes):
            ndata = self.graph.nodes[nid]
            ntype = ndata["node_type"]
            label = _cypher_escape(str(ndata["label"]))
            var = _cypher_var(nid)
            lines.append(
                f'MERGE ({var}:{ntype} {{id: "{_cypher_escape(nid)}"}}) '
                f'SET {var}.label = "{label}";'
            )
        for src, dst, data in selected_edges:
            rel = data["rel_type"]
            s_var = _cypher_var(src)
            d_var = _cypher_var(dst)
            weight = float(data.get("weight", 1.0))
            quote = data.get("evidence_quote")
            if quote:
                lines.append(
                    f'MERGE ({s_var})-[:{rel} {{weight: {weight:.4f}, '
                    f'evidence_quote: "{_cypher_escape(str(quote))}"}}]->({d_var});'
                )
            else:
                lines.append(
                    f"MERGE ({s_var})-[:{rel} {{weight: {weight:.4f}}}]->({d_var});"
                )
        return "\n".join(lines)

    def render_summary_markdown(self) -> str:
        stats = self.get_stats()
        analytics = self.query_analytics_v3()
        lines: list[str] = [
            "# 정책 온톨로지 · 지식그래프(KG) 구축 리포트",
            "",
            f"- **DB 경로**: `{self.db_path}`",
            f"- **총 정책 공고**: {stats['policies']}편",
            f"- **그래프 노드**: {stats['nodes']}개 | **관계 엣지**: {stats['edges']}개",
            "",
            "## 1. 노드 · 엣지 구성",
            "",
            f"- 노드 유형별: `{json.dumps(stats['nodes_by_type'], ensure_ascii=False)}`",
            f"- 관계 유형별: `{json.dumps(stats['edges_by_type'], ensure_ascii=False)}`",
            "",
            "## 2. Q8. 제약조건 및 중복지원 경합(`OVERLAP_RISK`) 집계",
            "",
            "| 관계 유형 | 제약·경합 | 건수 |",
            "| --- | --- | ---: |",
        ]
        for row in analytics["Q8"]:
            lines.append(
                f"| {row['rel_type']} | {row['constraint_or_pair']} | {row['edge_count']} |"
            )

        lines.extend(
            [
                "",
                "## 3. Q9. 마감월별 분포 및 최대 지원금",
                "",
                "| 마감월 | 공고 수 | 최대 지원금(원) | 평균 지원금(원) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in analytics["Q9"][:8]:
            max_amt = f"{row['max_amount_krw']:,}" if row["max_amount_krw"] else "-"
            avg_amt = f"{int(row['avg_amount_krw']):,}" if row["avg_amount_krw"] else "-"
            lines.append(
                f"| {row['deadline_month']} | {row['policy_count']} | {max_amt} | {avg_amt} |"
            )

        sample_related = self.find_related_policies("DEV_01", top_k=3)
        lines.extend(
            [
                "",
                "## 4. 단건 연계 조회 예시 (`DEV_01` 유사·중복주의 사업)",
                "",
            ]
        )
        for rel in sample_related:
            lines.append(
                f"- `{rel['policy_id']}` **{rel['title']}** "
                f"(유사도 {rel['score']:.2f}, 중복주의={rel['overlap_risk']}, "
                f"공통분야={rel['shared_domains']}, 공통대상={rel['shared_targets']})"
            )

        sample_curation = self.search_by_ontology(target="청년", limit=5)
        lines.extend(
            [
                "",
                "## 5. 큐레이션 조건 탐색 예시 (`target='청년'`, 상위 5건)",
                "",
            ]
        )
        for p in sample_curation:
            amt = f"{p['max_amount_krw']:,}원" if p["max_amount_krw"] else "금액 미기재"
            lines.append(
                f"- `{p['policy_id']}` **{p['title']}** "
                f"({p['primary_region']} · {p['primary_domain']} · {amt} · 제약={p['constraints']})"
            )
        lines.append("")
        return "\n".join(lines)
