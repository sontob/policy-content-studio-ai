"""Hybrid Policy RAG: Vector semantic search + BM25 + KG/SQL metadata filtering."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, Optional, Protocol

import numpy as np
from pydantic import BaseModel

from .kg_store import PolicyKnowledgeGraph
from .retriever import chunk_notice

_WORD_RE = re.compile(r"[가-힣A-Za-z0-9]{2,}")
_HANGUL_SEQ_RE = re.compile(r"[가-힣]{2,}")


class RAGHit(BaseModel):
    policy_id: str
    policy_title: str
    chunk_id: str
    heading: str
    text: str
    snippet: str
    score: float
    vector_score: float
    bm25_score: float
    primary_region: Optional[str] = None
    primary_domain: Optional[str] = None
    deadline_month: Optional[str] = None


class EmbeddingProvider(Protocol):
    provider_name: str
    dim: int

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: list[str]) -> np.ndarray: ...


def _korean_features(text: str) -> list[str]:
    """Extract word tokens plus Hangul character 2/3-grams for morphological resilience."""
    lowered = text.lower()
    words = _WORD_RE.findall(lowered)
    feats: list[str] = list(words)
    for seq in _HANGUL_SEQ_RE.findall(lowered):
        n = len(seq)
        for i in range(n - 1):
            feats.append(seq[i : i + 2])
        for i in range(n - 2):
            feats.append(seq[i : i + 3])
    return feats


class LocalKoreanEmbedder:
    """Zero-cost deterministic Korean dense embedder via signed feature hashing."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.provider_name = f"local-ko-hash-{dim}"

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        feats = _korean_features(text)
        if not feats:
            return vec
        counts = Counter(feats)
        for feat, freq in counts.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = (1.0 + math.log(freq)) * (1.4 if len(feat) > 3 else 1.0)
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.embed(t) for t in texts]).astype(np.float32)


class BedrockTitanEmbedder:
    """AWS Bedrock Titan Text Embeddings v2 provider with exponential backoff."""

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region_name: str = "ap-southeast-2",
        dim: int = 512,
        client: Any = None,
    ) -> None:
        self.model_id = model_id
        self.region_name = region_name
        self.dim = dim
        self._client = client
        self.provider_name = f"bedrock:{model_id}:{dim}"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        import boto3  # type: ignore[import-not-found]

        self._client = boto3.client("bedrock-runtime", region_name=self.region_name)
        return self._client

    def embed(self, text: str) -> np.ndarray:
        client = self._get_client()
        payload = json.dumps(
            {
                "inputText": text[:8000] if text.strip() else " ",
                "dimensions": self.dim,
                "normalize": True,
            }
        )
        delay = 2.0
        for attempt in range(4):
            try:
                resp = client.invoke_model(
                    modelId=self.model_id,
                    contentType="application/json",
                    accept="application/json",
                    body=payload,
                )
                raw = resp["body"].read()
                data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
                vec = np.asarray(data["embedding"], dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0.0:
                    vec /= norm
                return vec
            except Exception as exc:
                if "ThrottlingException" in type(exc).__name__ and attempt < 3:
                    time.sleep(delay)
                    delay *= 2.0
                    continue
                raise
        return np.zeros(self.dim, dtype=np.float32)

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._client is not None or len(texts) <= 4:
            return np.vstack([self.embed(t) for t in texts]).astype(np.float32)
        with ThreadPoolExecutor(max_workers=4) as pool:
            vecs = list(pool.map(self.embed, texts))
        return np.vstack(vecs).astype(np.float32)


def _bm25_scores(
    query: str,
    docs_tokens: list[list[str]],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> np.ndarray:
    """Compute Okapi BM25 scores across a list of tokenized chunks."""
    n_docs = len(docs_tokens)
    if n_docs == 0:
        return np.zeros(0, dtype=np.float32)
    q_tokens = set(_korean_features(query))
    if not q_tokens:
        return np.zeros(n_docs, dtype=np.float32)

    lengths = np.array([len(toks) for toks in docs_tokens], dtype=np.float32)
    avgdl = float(lengths.mean()) if lengths.size else 1.0
    avgdl = max(avgdl, 1.0)

    df: dict[str, int] = {}
    doc_counters: list[Counter[str]] = []
    for toks in docs_tokens:
        cnt = Counter(toks)
        doc_counters.append(cnt)
        for tok in q_tokens:
            if cnt.get(tok, 0) > 0:
                df[tok] = df.get(tok, 0) + 1

    scores = np.zeros(n_docs, dtype=np.float32)
    for tok in q_tokens:
        n_q = df.get(tok, 0)
        if n_q == 0:
            continue
        idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
        for i, cnt in enumerate(doc_counters):
            tf = cnt.get(tok, 0)
            if tf == 0:
                continue
            denom = tf + k1 * (1.0 - b + b * (float(lengths[i]) / avgdl))
            scores[i] += idf * ((tf * (k1 + 1.0)) / denom)
    return scores


def rerank_hits(
    query: str,
    hits: list[RAGHit],
    *,
    query_scope: Literal["global", "local"] = "local",
    top_k: int = 5,
) -> list[RAGHit]:
    """Stage-2 lightweight reranker blending Global (semantic) vs Local (exact clause) signals."""
    if not hits:
        return []

    q_words = set(_WORD_RE.findall(query.lower()))
    q_nums = set(re.findall(r"\d+(?:\.\d+)?", query))
    max_vec = max((h.vector_score for h in hits), default=1.0) or 1.0
    max_bm25 = max((h.bm25_score for h in hits), default=1.0) or 1.0

    local_headings = ("지원대상", "지원금액", "신청기간", "제외", "자부담", "선정", "대상")
    global_headings = ("사업개요", "개요", "목적", "지원내용")

    reranked: list[tuple[float, RAGHit]] = []
    for h in hits:
        vec_norm = max(0.0, h.vector_score) / max_vec
        bm25_norm = max(0.0, h.bm25_score) / max_bm25
        body = f"{h.policy_title} {h.heading} {h.text}".lower()
        body_words = set(_WORD_RE.findall(body))
        lex_overlap = (len(q_words & body_words) / len(q_words)) if q_words else 0.0
        num_bonus = 0.12 if (q_nums and any(n in body for n in q_nums)) else 0.0

        if query_scope == "global":
            heading_bonus = 0.08 if any(k in h.heading for k in global_headings) else 0.0
            final = 0.55 * vec_norm + 0.25 * bm25_norm + 0.20 * lex_overlap + heading_bonus + num_bonus
        else:
            heading_bonus = 0.08 if any(k in h.heading for k in local_headings) else 0.0
            final = 0.30 * vec_norm + 0.45 * bm25_norm + 0.25 * lex_overlap + heading_bonus + num_bonus

        reranked.append((round(final, 4), h))

    reranked.sort(key=lambda item: (-item[0], item[1].policy_id, item[1].chunk_id))
    out: list[RAGHit] = []
    for score_val, h in reranked[:top_k]:
        out.append(h.model_copy(update={"score": score_val}))
    return out


class HybridPolicyRAG:
    """Persistent Vector + BM25 + KG/SQL Hybrid RAG over policy notices."""

    def __init__(
        self,
        db_path: Path,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.db_path = db_path
        self.embedder: EmbeddingProvider = embedder or LocalKoreanEmbedder()
        self._records: list[dict[str, Any]] = []
        self._matrix: Optional[np.ndarray] = None
        self._doc_tokens: list[list[str]] = []

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def build_index(
        self,
        manifest_path: Path,
        notices_dir: Path,
        *,
        max_chars: int = 350,
    ) -> dict[str, Any]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        chunk_rows: list[tuple[str, str, int, str, str]] = []
        texts_to_embed: list[str] = []

        for meta in manifest:
            pid = str(meta["id"])
            text = (notices_dir / meta["filename"]).read_text(encoding="utf-8")
            chunks = chunk_notice(text, max_chars=max_chars)
            for ch in chunks:
                chunk_rows.append((pid, ch.chunk_id, ch.index, ch.heading, ch.text))
                texts_to_embed.append(f"{ch.heading}\n{ch.text}")

        matrix = self.embedder.embed_batch(texts_to_embed)

        with self._connect() as conn:
            conn.execute("DELETE FROM rag_chunks")
            conn.executemany(
                """
                INSERT INTO rag_chunks (
                    policy_id, chunk_id, chunk_index, heading, text,
                    embed_provider, embed_dim, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        pid,
                        cid,
                        cidx,
                        heading,
                        ctext,
                        self.embedder.provider_name,
                        self.embedder.dim,
                        matrix[i].astype(np.float32).tobytes(),
                    )
                    for i, (pid, cid, cidx, heading, ctext) in enumerate(chunk_rows)
                ],
            )

        self.load_index()
        return {
            "policies": len(manifest),
            "chunks": len(chunk_rows),
            "embed_provider": self.embedder.provider_name,
            "embed_dim": self.embedder.dim,
        }

    def load_index(self) -> int:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    rc.policy_id,
                    p.title AS policy_title,
                    p.primary_region,
                    p.primary_domain,
                    p.deadline_month,
                    rc.chunk_id,
                    rc.chunk_index,
                    rc.heading,
                    rc.text,
                    rc.embed_provider,
                    rc.embed_dim,
                    rc.embedding_blob
                FROM rag_chunks rc
                JOIN policies p ON p.policy_id = rc.policy_id
                ORDER BY rc.policy_id, rc.chunk_index
                """
            ).fetchall()

        if not rows:
            self._records = []
            self._matrix = None
            self._doc_tokens = []
            return 0

        records: list[dict[str, Any]] = []
        vecs: list[np.ndarray] = []
        doc_tokens: list[list[str]] = []
        for r in rows:
            vec = np.frombuffer(r["embedding_blob"], dtype=np.float32).copy()
            vecs.append(vec)
            records.append(
                {
                    "policy_id": r["policy_id"],
                    "policy_title": r["policy_title"],
                    "primary_region": r["primary_region"],
                    "primary_domain": r["primary_domain"],
                    "deadline_month": r["deadline_month"],
                    "chunk_id": r["chunk_id"],
                    "heading": r["heading"],
                    "text": r["text"],
                    "embed_provider": r["embed_provider"],
                    "embed_dim": int(r["embed_dim"]),
                }
            )
            doc_tokens.append(_korean_features(f"{r['policy_title']} {r['heading']} {r['text']}"))

        self._records = records
        self._matrix = np.vstack(vecs).astype(np.float32)
        self._doc_tokens = doc_tokens
        return len(records)

    def _ensure_loaded(self) -> None:
        if not self._records or self._matrix is None:
            self.load_index()

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "bm25"] = "hybrid",
        query_scope: Literal["global", "local"] = "local",
        use_reranker: bool = True,
        region: Optional[str] = None,
        target: Optional[str] = None,
        domain: Optional[str] = None,
        benefit: Optional[str] = None,
        constraint: Optional[str] = None,
        deadline_month: Optional[str] = None,
        policy_ids: Optional[set[str]] = None,
        rrf_k: int = 60,
    ) -> list[RAGHit]:
        self._ensure_loaded()
        if not self._records or self._matrix is None or not query.strip():
            return []

        allowed_ids: Optional[set[str]] = set(policy_ids) if policy_ids is not None else None
        if any(x is not None for x in (region, target, domain, benefit, constraint, deadline_month)):
            kg = PolicyKnowledgeGraph(self.db_path)
            kg_matches = kg.search_by_ontology(
                region=region,
                target=target,
                domain=domain,
                benefit=benefit,
                constraint=constraint,
                deadline_month=deadline_month,
                limit=500,
            )
            kg_ids = {m["policy_id"] for m in kg_matches}
            allowed_ids = kg_ids if allowed_ids is None else (allowed_ids & kg_ids)

        if allowed_ids is not None:
            pool_indices = [
                i for i, rec in enumerate(self._records) if rec["policy_id"] in allowed_ids
            ]
        else:
            pool_indices = list(range(len(self._records)))

        if not pool_indices:
            return []

        sub_matrix = self._matrix[pool_indices]
        q_vec = self.embedder.embed(query)
        vec_scores = sub_matrix @ q_vec

        sub_tokens = [self._doc_tokens[i] for i in pool_indices]
        bm25_scores = _bm25_scores(query, sub_tokens)

        n_pool = len(pool_indices)
        stage1_k = min(n_pool, top_k * 3) if (use_reranker and mode == "hybrid") else top_k
        if mode == "vector":
            order = np.argsort(-vec_scores)[:stage1_k]
            final_scores = [float(vec_scores[idx]) for idx in order]
        elif mode == "bm25":
            order = np.argsort(-bm25_scores)[:stage1_k]
            final_scores = [float(bm25_scores[idx]) for idx in order]
        else:
            vec_rank_order = np.argsort(-vec_scores)
            bm25_rank_order = np.argsort(-bm25_scores)
            vec_ranks = np.empty(n_pool, dtype=np.int32)
            bm25_ranks = np.empty(n_pool, dtype=np.int32)
            vec_ranks[vec_rank_order] = np.arange(1, n_pool + 1)
            bm25_ranks[bm25_rank_order] = np.arange(1, n_pool + 1)

            w_vec, w_bm25 = (1.25, 0.75) if query_scope == "global" else (0.85, 1.15)
            rrf_scores = (w_vec / (rrf_k + vec_ranks)) + (w_bm25 / (rrf_k + bm25_ranks))
            order = np.argsort(-rrf_scores)[:stage1_k]
            final_scores = [float(rrf_scores[idx]) for idx in order]

        hits: list[RAGHit] = []
        for local_idx, f_score in zip(order, final_scores):
            rec = self._records[pool_indices[int(local_idx)]]
            snippet = " ".join(rec["text"].split())[:150]
            hits.append(
                RAGHit(
                    policy_id=rec["policy_id"],
                    policy_title=rec["policy_title"],
                    chunk_id=rec["chunk_id"],
                    heading=rec["heading"],
                    text=rec["text"],
                    snippet=snippet,
                    score=round(f_score, 4),
                    vector_score=round(float(vec_scores[int(local_idx)]), 4),
                    bm25_score=round(float(bm25_scores[int(local_idx)]), 4),
                    primary_region=rec["primary_region"],
                    primary_domain=rec["primary_domain"],
                    deadline_month=rec["deadline_month"],
                )
            )
        if use_reranker and mode == "hybrid":
            return rerank_hits(query, hits, query_scope=query_scope, top_k=top_k)
        return hits

    def get_stats(self) -> dict[str, Any]:
        self._ensure_loaded()
        policy_set = {r["policy_id"] for r in self._records}
        provider = self._records[0]["embed_provider"] if self._records else self.embedder.provider_name
        dim = self._records[0]["embed_dim"] if self._records else self.embedder.dim
        n_chunks = len(self._records)
        n_policies = len(policy_set)
        return {
            "policies": n_policies,
            "chunks": n_chunks,
            "avg_chunks_per_policy": round(n_chunks / n_policies, 1) if n_policies else 0.0,
            "embed_provider": provider,
            "embed_dim": dim,
        }

    def render_rag_summary_markdown(self) -> str:
        stats = self.get_stats()
        lines: list[str] = [
            "# 하이브리드 RAG 인덱스 및 검색 검증 리포트",
            "",
            f"- **DB 경로**: `{self.db_path}`",
            f"- **색인 대상**: {stats['policies']}편 공고 → **{stats['chunks']}개 조항 청크** (평균 {stats['avg_chunks_per_policy']}개/편)",
            f"- **임베딩 공급자**: `{stats['embed_provider']}` (`dim={stats['embed_dim']}`)",
            "- **결합 방식**: Dense Vector (Cosine) + Okapi BM25 → RRF(`k=60`) + KG/SQL 온톨로지 사전 필터",
            "",
        ]

        samples = [
            ("질의 1 (전체 하이브리드)", "청년 어촌 정착 지원금 월 110만원", {}),
            ("질의 2 (일상어 의미 검색)", "월세 주거비 부담 덜어주는 청년 지원", {}),
            ("질의 3 (KG/SQL 지역·분야 필터 결합)", "스포츠 강좌 이용권 자부담", {"region": "경기", "domain": "복지·체육"}),
        ]
        for title, q, filters in samples:
            hits = self.search(q, top_k=3, mode="hybrid", **filters)
            lines.append(f"## {title}: `{q}`")
            if filters:
                lines.append(f"- 적용 필터: `{filters}`")
            lines.append("")
            for rank, h in enumerate(hits, start=1):
                lines.append(
                    f"{rank}. `{h.policy_id}` **{h.policy_title}** (`{h.chunk_id}` · {h.heading}) "
                    f"— RRF `{h.score:.4f}` (vec `{h.vector_score:.3f}`, bm25 `{h.bm25_score:.2f}`)"
                )
                lines.append(f"   - 근거 발췌: {h.snippet}")
            lines.append("")
        return "\n".join(lines)
